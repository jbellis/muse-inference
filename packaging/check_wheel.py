# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Check the wheel's native payload and install it without build tools."""

from __future__ import annotations

import argparse
import json
import os
import re
import runpy
import subprocess
import tempfile
import tomllib
import venv
import zipfile
from email.parser import Parser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINUX_TAGS = {
    "py3-none-linux_x86_64",
    "py3-none-manylinux_2_28_x86_64",
    "py3-none-manylinux_2_34_x86_64",
}


def parse_name(name: str, version: str) -> tuple[str | None, str]:
    """Split a wheel name into its optional local version label and its tag."""
    match = re.fullmatch(
        rf"muse_inference-{re.escape(version)}(?:\+([a-z0-9]+(?:\.[a-z0-9]+)*))?-(.+)\.whl", name
    )
    return (match[1], match[2]) if match else (None, "")


def linux_runtime(provenance: dict, local: str | None, linux: dict) -> frozenset[str]:
    """Libraries a Linux wheel may load from the system, given its backend's provenance."""
    backend = provenance.get("backend")
    if backend == "cuda" and local is not None:
        raise ValueError("CUDA wheels must not carry a local version")
    if backend == "cuda" and provenance.get("cuda_version") == "13.2":
        return linux["CUDA_DRIVER_LIBRARIES"]
    if backend == "rocm":
        version, targets = provenance.get("rocm_version"), provenance.get("gpu_targets")
        if not (
            isinstance(version, str)
            and re.fullmatch(r"\d+\.\d+", version)
            and isinstance(targets, str)
            and re.fullmatch(r"gfx[0-9a-z]+(?:;gfx[0-9a-z]+)*", targets)
        ):
            raise ValueError("ROCm wheels require rocm_version and gpu_targets provenance")
        if local != f"rocm{version}":
            raise ValueError(f"ROCm {version} wheels must carry the local version rocm{version}")
        # A ROCm worker uses the GCC runtime that manylinux_2_34 systems provide.
        return linux["rocm_runtime_libraries"](version) | linux["CXX_RUNTIME_LIBRARIES"]
    raise ValueError("Linux wheels require CUDA 13.2 provenance, or ROCm provenance and version")


# Any library of the ROCm runtime, listed or not: it comes from the system or AMD's runtime
# wheels, so a payload that links one more must leave it out rather than bundle a copy.
ROCM_RUNTIME = re.compile(r"lib(?:amdhip64|amd_comgr|hsa-runtime64|hsakmt|hip\w*|roc\w*|MIOpen|rccl)\.so(?:\.\d+)*")


def check_unbundled(native: Path, system: frozenset[str]) -> None:
    """The libraries a wheel loads from the system must not also ship inside it."""
    shipped = sorted({name for name in system if (native / name).exists()}
                     | {path.name for path in native.iterdir() if ROCM_RUNTIME.fullmatch(path.name)})
    if shipped:
        raise ValueError(f"System runtime libraries must not ship in the wheel: {', '.join(shipped)}")


def file_runtime(binary: Path, provenance: dict, system: frozenset[str], linux: dict) -> frozenset[str]:
    """What one file may load from the system. In a ROCm wheel only the HIP backend, which ggml
    loads only where ROCm is present, may link the ROCm runtime; the worker and CPU modules must
    start without it, so a host without ROCm still serves on the CPU."""
    if provenance.get("backend") != "rocm":
        return system
    if binary.name == runpy.run_path(str(ROOT / "packaging/rocm.py"))["HIP_MODULE"]:
        return system
    return system - linux["rocm_runtime_libraries"](provenance["rocm_version"])


def install_environment(environment: Path, root: Path) -> dict[str, str]:
    """The installed wheel's environment: no source tree, Xcode or local catalog leaks in."""
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "MUSE_INFERENCE_CATALOG"):
        env.pop(name, None)
    env.update(PATH=str(environment / "bin"), DEVELOPER_DIR=str(root / "no-xcode"))
    return env


def check_modules(native: Path, provenance: dict) -> None:
    """A ROCm wheel's worker loads ggml's CPU and HIP backends from its own directory."""
    if provenance.get("backend") != "rocm":
        return
    rocm = runpy.run_path(str(ROOT / "packaging/rocm.py"))
    missing = [name for name in rocm["REQUIRED_MODULES"] if not (native / name).is_file()]
    if missing or provenance.get("ggml_backend_dl") is not True:
        raise ValueError(f"ROCm wheels need runtime-loaded ggml modules: {', '.join(missing) or 'ggml_backend_dl'}")


def check_cuda_ffmpeg(worker: Path, provenance: dict, notices: str, linux: dict) -> None:
    if provenance.get("backend") != "cuda" or "ffmpeg_version" not in provenance:
        return
    ffmpeg = runpy.run_path(str(ROOT / "packaging/ffmpeg.py"))
    if provenance["ffmpeg_version"] != ffmpeg["VERSION"] or ffmpeg["URL"] not in notices:
        raise ValueError("CUDA wheel must identify its FFmpeg source in the third-party notices")
    if not (worker.parent / ffmpeg["ARCHIVE"]).is_file():
        raise ValueError("CUDA wheel must carry its corresponding FFmpeg source archive")
    needed = linux["needed"](worker)
    for name in ffmpeg["LIBRARIES"]:
        if not any(re.fullmatch(rf"lib{name}(?:-[^.]+)?\.so(?:\.\d+)+", lib) for lib in needed):
            raise ValueError(f"CUDA wheel's MP4 worker does not link lib{name}")


def _sort_sm(archs: set[str] | frozenset[str]) -> list[str]:
    return sorted(archs, key=lambda arch: (int(re.search(r"\d+", arch)[0]), arch))


def check_cuda_architectures(native: Path, provenance: dict, tag: str, linux: dict) -> None:
    """Every bundled CUDA binary must carry the architectures declared in provenance.

    Portable manylinux wheels must declare an explicit architecture list with a +PTX
    fallback (not ``native``), so a wheel built on one GPU still runs across supported
    architectures instead of shipping single-SM cubins.
    """
    if provenance.get("backend") != "cuda":
        return
    spec = provenance.get("cuda_architectures")
    portable = "manylinux" in tag
    if portable:
        if not isinstance(spec, str) or not spec.strip() or spec.strip() == "native":
            raise ValueError(
                f"Portable CUDA wheels require explicit cuda_architectures, not {spec!r}"
            )
        expected_cubins, expected_ptx = linux["parse_cuda_architectures"](spec)
        if not expected_ptx:
            raise ValueError(
                f"Portable CUDA wheels require a +PTX fallback in cuda_architectures: {spec!r}"
            )
    elif spec is None or (isinstance(spec, str) and spec.strip() == "native"):
        expected_cubins = expected_ptx = None
    else:
        expected_cubins, expected_ptx = linux["parse_cuda_architectures"](spec)

    binaries = sorted(
        [native / "muse_glimmer_batching_worker", *native.glob("*.so*")],
        key=lambda path: path.name,
    )
    for binary in binaries:
        if not binary.is_file():
            continue
        is_shims = (
            re.fullmatch(r"libaoti_cuda_shims(?:-[^.]+)?\.so(?:\.\d+)*", binary.name) is not None
        )
        if not is_shims and not linux["has_cuda_fatbin"](binary):
            continue
        cubins, ptxs = linux["cuda_device_code"](binary)
        if not cubins and not ptxs:
            raise ValueError(f"CUDA library contains no device code: {binary.name}")
        if expected_cubins is None:
            continue
        units = max((*cubins.values(), *ptxs.values()))
        missing_cubins = _sort_sm({a for a in expected_cubins if cubins.get(a, 0) < units})
        missing_ptx = _sort_sm({a for a in expected_ptx if ptxs.get(a, 0) < units})
        if missing_cubins or missing_ptx:
            problems = []
            if missing_cubins:
                problems.append("missing cubins: " + ", ".join(missing_cubins))
            if missing_ptx:
                problems.append(
                    "missing PTX: " + ", ".join(a.replace("sm_", "compute_", 1) for a in missing_ptx)
                )
            raise ValueError(
                f"{binary.name} does not match cuda_architectures ({spec}): " + "; ".join(problems)
            )


def check_notices(notices: str, provenance: dict) -> None:
    """A ROCm wheel's notices cover exactly the third-party code its worker and modules contain."""
    if provenance.get("backend") != "rocm":
        return
    rocm = runpy.run_path(str(ROOT / "packaging/rocm.py"))
    covered = {header.rsplit("/", 1)[0] for header in re.findall(r"^--- (.+) ---$", notices, re.MULTILINE)}
    expected = {*rocm["LICENSE_ROOTS"], *rocm["PAYLOAD_LICENSES"]}
    if covered != expected:
        missing, extra = sorted(expected - covered), sorted(covered - expected)
        raise ValueError(f"ROCm wheel notices differ from its contents: missing {missing}, extra {extra}")
    sections = re.split(r"^--- (.+) ---$", notices, flags=re.MULTILINE)[1:]
    empty = [header for header, text in zip(sections[::2], sections[1::2]) if not text.strip()]
    if empty:
        raise ValueError(f"ROCm wheel notices have empty license texts: {', '.join(empty)}")


def check_wheel(wheel: Path) -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    minimum = project["tool"]["muse-inference"]["macos-deployment-target"]
    version = project["project"]["version"]
    target = tuple(map(int, minimum.split(".")))
    local, candidate_tag = parse_name(wheel.name, version)
    linux = candidate_tag in LINUX_TAGS
    tag = candidate_tag if linux else f"py3-none-macosx_{target[0]}_0_arm64"
    # Only Linux GPU backends ship local-version wheels, and only on GitHub Releases.
    full_version = f"{version}+{local}" if local and linux else version
    if wheel.name != f"muse_inference-{full_version}-{tag}.whl":
        raise ValueError(f"Expected muse-inference {version} ({tag}), got {wheel.name}")
    with zipfile.ZipFile(wheel) as archive, tempfile.TemporaryDirectory() as directory:
        # Setuptools can place the package at the root or under .data/purelib.
        if any(
            re.match(r"^(?:[^/]+\.data/(?:purelib|platlib)/)?muse_glimmer(?:/|\.py$)", name)
            for name in archive.namelist()
        ):
            raise ValueError("Wheel contains the obsolete muse_glimmer Python package")
        worker_name = next(
            name
            for name in archive.namelist()
            if name.endswith("muse_inference/_native/muse_glimmer_batching_worker")
        )
        package = worker_name.rsplit("/_native/", 1)[0]
        for name in (
            "_native/muse_glimmer_batching_worker",
            *(() if linux else ("_native/mlx.metallib",)),
            "_native/THIRD_PARTY_NOTICES",
            "_vendor/LICENSE",
            "_vendor/glimmer/serve_batching.py",
            "_vendor/llm_server/server.py",
            "default_config.toml",
            "models.yaml",
            *(
                f"tokenizers/{model}/{asset}"
                for model in ("glimmer_1_0", "glimmer_1_5")
                for asset in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
            ),
        ):
            if not archive.getinfo(f"{package}/{name}").file_size:
                raise ValueError(f"Empty wheel resource: {name}")
        provenance = json.loads(archive.read(f"{package}/_vendor/provenance.json"))
        if (
            not re.fullmatch(r"[0-9a-f]{40}", provenance["revision"])
            or "local_changes" in provenance
        ):
            raise ValueError("Release wheels require a clean, pinned ExecuTorch revision")
        info = archive.getinfo(worker_name)
        if not (info.external_attr >> 16) & 0o111:
            raise ValueError("Packaged worker is not executable")
        worker = Path(directory) / "worker"
        worker.write_bytes(archive.read(info))
        if linux:
            linux_build = runpy.run_path(str(ROOT / "packaging/linux.py"))
            system = linux_runtime(provenance, local, linux_build)
            native = Path(directory) / "native"
            native.mkdir()
            for name in archive.namelist():
                if name.startswith(f"{package}/_native/") and not name.endswith("/"):
                    filename = name.rsplit("/", 1)[1]
                    (native / filename).write_bytes(archive.read(name))
            check_unbundled(native, system)
            for binary in (native / "muse_glimmer_batching_worker", *native.glob("*.so*")):
                allowed = file_runtime(binary, provenance, system, linux_build)
                linux_build["check_elf"](binary, bundled=True, system=allowed)
            check_modules(native, provenance)
            notices = (native / "THIRD_PARTY_NOTICES").read_text()
            check_notices(notices, provenance)
            check_cuda_ffmpeg(native / "muse_glimmer_batching_worker", provenance, notices, linux_build)
            check_cuda_architectures(native, provenance, tag, linux_build)
        else:
            architecture = subprocess.check_output(
                ["lipo", "-archs", str(worker)], text=True
            ).strip()
            if architecture != "arm64":
                raise ValueError(f"Packaged worker has the wrong architecture: {architecture}")
            load_commands = subprocess.check_output(["otool", "-l", str(worker)], text=True)
            versions = re.findall(
                r"LC_BUILD_VERSION.*?minos (\d+)\.(\d+)", load_commands, re.DOTALL
            )
            metal = archive.read(f"{package}/_native/mlx.metallib")
            metal_versions = re.findall(rb"air64[\w.]*-apple-macosx(\d+)\.(\d+)", metal)
            for name, values in (("worker", versions), ("Metal library", metal_versions)):
                if {tuple(map(int, value)) for value in values} != {target}:
                    raise ValueError(
                        f"{name} must be compiled for the macOS {minimum} deployment target"
                    )
            links = subprocess.check_output(["otool", "-L", str(worker)], text=True)
            for line in links.splitlines()[1:]:
                dependency = line.strip().split(" (", 1)[0]
                if not dependency.startswith(("/System/Library/", "/usr/lib/")):
                    raise ValueError(f"Wheel depends on an unbundled library: {dependency}")
        metadata = next(name for name in archive.namelist() if name.endswith(".dist-info/WHEEL"))
        if f"Tag: {tag}" not in archive.read(metadata).decode():
            raise ValueError("Wheel metadata and filename tags disagree")
        metadata = metadata.removesuffix("WHEEL") + "METADATA"
        distribution = Parser().parsestr(archive.read(metadata).decode())
        if distribution["Name"] != "muse-inference" or distribution["Version"] != full_version:
            raise ValueError("Wheel metadata and release version disagree")
    print(f"Verified {wheel.name}: native payload and bundled dependencies.")


# Run inside the installed wheel's environment, from an empty working directory: every
# packaged model this installation can serve must give the launcher valid options. The
# ROCm worker serves only .ptn exports and the other workers only .pte ones; a ROCm wheel
# whose catalog has no .ptn export yet checks the default model's profile with a .ptn.
INSTALLED_MODELS_CHECK = """
import platform
from pathlib import Path
from muse_inference._vendor.glimmer.serve_batching import _parse_args
from muse_inference.catalog import is_model, load_catalog
from muse_inference.config import Settings, load_settings
from muse_inference.download import _model_source
from muse_inference.glimmer import server_options
from muse_inference.resources import installed_backend

target = f'{platform.system().lower()}-{platform.machine().lower()}'
pte = Path.cwd() / 'model.pte'
pte.touch()
pte.with_name('aoti_cuda_blob.ptd').touch()
ptn = Path.cwd() / 'model.ptn'
ptn.touch()
rocm = installed_backend() == 'rocm'
catalog = load_catalog()
tokenizers, workers = set(), set()


def check(profile, model):
    values = {**profile.model_dump(include=set(Settings.model_fields), exclude_none=True), 'native_device': 'cpu'}
    if values.get('dflash_draft'):
        # A variant names its draft by filename, next to its model.
        draft = model.with_name(values['dflash_draft'])
        draft.touch()
        values['dflash_draft'] = str(draft)
    settings = load_settings(values)
    _parse_args(server_options(model, settings))
    tokenizers.add(settings.tokenizer)
    workers.add(settings.worker)


for name, release in catalog.models.items():
    for variant, locations in release.variants.items():
        if target in locations:
            # The export's model decides, not a draft beside it; a directory-only entry names
            # its model only online, so it counts as a .pte here.
            model = next((file for file in locations[target].files or () if is_model(file)), '')
            native = Path(model).suffix == '.ptn'
            if native == rocm:
                # Validate every profile for this engine, regardless of the build host's GPU.
                check(_model_source(name, variant, servable=False), ptn if native else pte)
if rocm and not workers:
    check(catalog.models[catalog.resolve('glimmer')].serving, ptn)
assert tokenizers and workers, f'No packaged model for {target}'
"""


# Also run inside the installed wheel's environment, after INSTALLED_MODELS_CHECK: the ROCm
# worker must report a CPU without the ROCm runtime, which the HIP backend alone loads at run
# time. The fresh environment has none of AMD's runtime wheels, and CI runs this before it
# installs them.
INSTALLED_DEVICE_CHECK = """
import os
from muse_inference.glimmer import parse_device_report, probe_native_devices
from muse_inference.resources import installed_backend
from muse_inference.runtime import native_dir

if installed_backend() == 'rocm':
    env = {key: value for key, value in os.environ.items() if key != 'LD_LIBRARY_PATH'}
    for name in workers:
        result = probe_native_devices(native_dir() / name, env)
        report = parse_device_report(result) if result is not None else None
        assert report is not None and 'cpu' in report.types and report.returncode == 0, (
            f'{name} reports no CPU device without the ROCm runtime: {result and (result.stdout + result.stderr)}')
"""


INSTALL_CHECK = """
import importlib.util
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from muse_inference.resources import resource_path
from muse_inference.runtime import native_dir
from transformers import AutoTokenizer

assert all(shutil.which(tool) is None for tool in ('git', 'cmake', 'clang', 'xcrun', 'make'))
assert importlib.util.find_spec('torch') is None
assert native_dir().resolve().is_relative_to(Path(sys.prefix).resolve())
assert resource_path('default_config.toml').resolve().is_relative_to(Path(sys.prefix).resolve())
""" + INSTALLED_MODELS_CHECK + INSTALLED_DEVICE_CHECK + """
for directory in tokenizers:
    tokenizer = AutoTokenizer.from_pretrained(resource_path(directory), local_files_only=True)
    assert tokenizer.decode(tokenizer.encode('Hello.', add_special_tokens=False)) == 'Hello.'
for name in workers:
    worker = subprocess.run([str(native_dir() / name), '--help'], capture_output=True, text=True)
    assert worker.returncode in (0, 1) and 'prefix_checkpoint_prompt_end' in worker.stdout + worker.stderr, worker.stderr
assert subprocess.check_output(['muse-inference', '--version'], text=True).strip() == version('muse-inference')
subprocess.run(['muse-inference', 'serve', '--help'], check=True)
print('Wheel installed and native worker started without source/build tools or PyTorch.')
"""


def test_install(wheel: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="muse-inference-wheel-") as directory:
        root = Path(directory)
        environment = root / "venv"
        venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / "bin/python"
        env = install_environment(environment, root)
        subprocess.run(
            [
                str(python),
                "-I",
                "-m",
                "pip",
                "install",
                "--only-binary=:all:",
                str(wheel.resolve()),
            ],
            cwd=root,
            env=env,
            check=True,
        )
        subprocess.run(
            [
                str(python),
                "-I",
                "-c",
                INSTALL_CHECK,
            ],
            cwd=root,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument(
        "--install", action="store_true", help="Test a fresh binary-only installation"
    )
    args = parser.parse_args()
    check_wheel(args.wheel)
    if args.install:
        test_install(args.wheel)
