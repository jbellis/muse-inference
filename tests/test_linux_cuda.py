# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Check Linux serving options and a relocated native payload without a GPU."""

import os
import platform
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest
from muse_inference import runtime
from muse_inference.config import load_settings

ROOT = Path(__file__).resolve().parents[1]


def test_cuda_compiler_rejects_mixed_toolkits_and_accepts_aliases(tmp_path, monkeypatch):
    select = runpy.run_path(str(ROOT / "packaging/build_native.py"))["cuda_compiler"]
    toolkit = tmp_path / "cuda-13.2"
    nvcc = toolkit / "bin/nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 13.2, V13.2.86'\n")
    nvcc.chmod(0o755)
    other = tmp_path / "cuda-12.8/bin/nvcc"
    other.parent.mkdir(parents=True)
    other.touch(mode=0o755)
    monkeypatch.setenv("CUDA_HOME", str(toolkit))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setenv("CUDACXX", str(other))
    with pytest.raises(RuntimeError, match="conflicts"):
        select()
    alias = tmp_path / "current-nvcc"
    alias.symlink_to(nvcc)
    monkeypatch.setenv("CUDACXX", f"{alias} --allow-unsupported-compiler")
    assert select()[:2] == (nvcc, "--allow-unsupported-compiler")
    monkeypatch.delenv("CUDA_HOME")
    assert select()[:2] == (nvcc, "--allow-unsupported-compiler")


def test_linux_solo_loads_the_cuda_data_file(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    model = tmp_path / "solo.pte"
    data = tmp_path / "aoti_cuda_blob.ptd"
    data.write_bytes(b"data")
    settings = load_settings({})
    assert settings.dflash is False
    options = runtime.server_options(model, settings)
    assert options[options.index("--backend") + 1] == "cuda"
    assert options[options.index("--data-path") + 1] == str(data)
    assert "--dflash" not in options and "--dflash-n-draft" not in options
    data.unlink()
    with pytest.raises(ValueError, match="CUDA export data missing"):
        runtime.server_options(model, settings)


def test_macos_keeps_mlx_and_dflash_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    options = runtime.server_options(tmp_path / "model.pte", load_settings({}))
    assert options[options.index("--backend") + 1] == "mlx"
    assert "--data-path" not in options
    assert "--dflash" in options


@pytest.mark.parametrize(("system", "drafts"), [("Darwin", 7), ("Linux", 15)])
def test_default_draft_count_follows_the_backend(tmp_path, monkeypatch, system, drafts):
    monkeypatch.setattr(platform, "system", lambda: system)
    # CUDA keeps DFlash off for a local model; Mac turns it on.
    assert load_settings({}).dflash is (system == "Darwin")
    assert load_settings({}).dflash_n_draft == drafts
    # A pulled DFlash variant that sets no count gets the backend's.
    pulled = load_settings({}, model_defaults={"dflash": True})
    assert (pulled.dflash, pulled.dflash_n_draft) == (True, drafts)
    # A pulled variant's count and an explicit option still win over the backend default.
    assert load_settings({}, model_defaults={"dflash_n_draft": 3}).dflash_n_draft == 3
    assert load_settings({"dflash_n_draft": 0}).dflash_n_draft == 0
    tmp_path.joinpath("model.pte").touch()
    tmp_path.joinpath("aoti_cuda_blob.ptd").touch()
    options = runtime.server_options(tmp_path / "model.pte", load_settings({"dflash": True}))
    assert options[options.index("--dflash-n-draft") + 1] == str(drafts)


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_ldd_missing_symbol_version_is_an_error_at_exit_zero(monkeypatch, stream):
    result = subprocess.CompletedProcess(["ldd"], 0, stdout="", stderr="")
    setattr(result, stream, "worker: libstdc++.so.6: version `GLIBCXX_3.4.30' not found (required by worker)\n")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: result)
    dependencies = runpy.run_path(str(ROOT / "packaging/linux.py"))["dependencies"]
    with pytest.raises(ValueError, match="GLIBCXX_3.4.30"):
        dependencies(Path("worker"))


@pytest.mark.parametrize(("name", "variant"), [
    ("libggml-cpu-haswell.so", True), ("libggml-cpu-x64.so", False), ("libggml-hip.so", False),
    ("libggml-base.so.1", False), ("muse_glimmer_batching_worker", False), ("libggml-cpu.so", False),
])
def test_only_ggml_cpu_variants_may_exceed_the_cpu_baseline(name, variant):
    assert runpy.run_path(str(ROOT / "packaging/linux.py"))["cpu_variant"](Path(name)) is variant


def test_rocm_runtime_library_names_follow_the_release_line():
    names = runpy.run_path(str(ROOT / "packaging/linux.py"))["rocm_runtime_libraries"]
    assert names("6.4") == {"libamdhip64.so.6", "libhipblas.so.2", "librocblas.so.4"}
    assert names("7.0") == names("10.0") == {"libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5"}


def fake_elf(monkeypatch, needed, ldd, stderr=""):
    dynamic = "".join(f" 0x0000000000000001 (NEEDED)             Shared library: [{name}]\n" for name in needed)
    monkeypatch.setattr(subprocess, "check_output", lambda argv, **kwargs: dynamic)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(["ldd"], 0, stdout=ldd, stderr=stderr))


def test_rocm_runtime_stays_unbundled_only_when_allowed(monkeypatch):
    stdout = "\tlibamdhip64.so.7 => not found\n\tlibz.so.1 => /native/libz.so.1 (0x00007f0000000000)\n"
    fake_elf(monkeypatch, ["libamdhip64.so.7", "libz.so.1"], stdout)
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    with pytest.raises(ValueError, match="Unresolved native dependency: libamdhip64.so.7"):
        linux["dependencies"](Path("worker"), isolated=True)
    allowed = linux["rocm_runtime_libraries"]("10.0")
    assert linux["dependencies"](Path("worker"), isolated=True, system=allowed) == {"libz.so.1": Path("/native/libz.so.1")}


def test_only_cuda_wheels_may_load_the_nvidia_driver_from_the_system(monkeypatch):
    # An AMD-only host has no libcuda, so a ROCm wheel that needs it would not load there.
    fake_elf(monkeypatch, ["libcuda.so.1"], "\tlibcuda.so.1 => not found\n")
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    check = runpy.run_path(str(ROOT / "packaging/check_wheel.py"))["linux_runtime"]
    cuda = check({"backend": "cuda", "cuda_version": "13.2"}, None, linux)
    rocm = check({"backend": "rocm", "rocm_version": "10.0", "gpu_targets": "gfx942"}, "rocm10.0", linux)
    assert linux["dependencies"](Path("worker"), isolated=True, system=cuda) == {}
    with pytest.raises(ValueError, match="Unresolved native dependency: libcuda.so.1"):
        linux["dependencies"](Path("worker"), isolated=True, system=rocm)


# On a host with ROCm in the loader cache, ldd also lists the ROCm runtime's own dependencies.
ROCM_CLOSURE = """\tlibamdhip64.so.7 => /opt/rocm/lib/libamdhip64.so.7 (0x00007f0000000000)
\tlibhsa-runtime64.so.1 => /opt/rocm/lib/libhsa-runtime64.so.1 (0x00007f0000000000)
\tlibamd_comgr.so.3 => /opt/rocm/lib/libamd_comgr.so.3 (0x00007f0000000000)
\tlibhipblaslt.so.1 => /opt/rocm/lib/libhipblaslt.so.1 (0x00007f0000000000)
\tlibdrm_amdgpu.so.1 => /lib64/libdrm_amdgpu.so.1 (0x00007f0000000000)
\tlibggml-base.so.1 => /native/libggml-base.so.1 (0x00007f0000000000)
"""


def test_a_resolved_rocm_runtime_does_not_count_as_the_wheels_own(monkeypatch):
    fake_elf(monkeypatch, ["libamdhip64.so.7", "libggml-base.so.1", "libc.so.6"], ROCM_CLOSURE)
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    allowed = linux["rocm_runtime_libraries"]("10.0")
    assert linux["dependencies"](Path("/native/libggml-hip.so"), isolated=True, system=allowed) == {
        "libggml-base.so.1": Path("/native/libggml-base.so.1"),
    }


@pytest.mark.parametrize(("requirer", "raises"), [("/opt/rocm/lib/libhsa-runtime64.so.1", False), ("/native/libggml-hip.so", True)])
def test_symbol_versions_are_checked_for_the_wheels_own_files(monkeypatch, requirer, raises):
    stderr = f"/native/libggml-hip.so: /lib64/libstdc++.so.6: version `GLIBCXX_3.4.32' not found (required by {requirer})\n"
    fake_elf(monkeypatch, ["libamdhip64.so.7"], ROCM_CLOSURE, stderr)
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))

    def check():
        return linux["dependencies"](Path("/native/libggml-hip.so"), isolated=True, system=linux["rocm_runtime_libraries"]("10.0"))

    if raises:
        with pytest.raises(ValueError, match="GLIBCXX_3.4.32"):
            check()
    else:
        assert check() == {}


@pytest.mark.skipif(platform.system() != "Linux", reason="ELF test")
@pytest.mark.parametrize("isa", [2, 4])
def test_native_payload_enforces_x86_64_v2_baseline(tmp_path, isa):
    for tool in ("gcc", "readelf", "ldd"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} required for native packaging test")
    source = tmp_path / "worker.c"
    source.write_text("int main(void) { return 0; }\n")
    note = tmp_path / "isa.S"
    note.write_text(
        '.section .note.gnu.property,"a"\n.p2align 3\n'
        '.long 4,16,5\n.asciz "GNU"\n.p2align 3\n'
        f'.long 0xc0008002,4,{isa},0\n'
        '.section .note.GNU-stack,"",@progbits\n'
    )
    binary = tmp_path / "worker"
    subprocess.run(["gcc", str(source), str(note), "-o", str(binary)], check=True)
    check = runpy.run_path(str(ROOT / "packaging/linux.py"))["check_elf"]
    if isa == 2:
        check(binary)
    else:
        with pytest.raises(ValueError, match="exceeds the x86-64-v2 CPU baseline"):
            check(binary)


@pytest.mark.skipif(platform.system() != "Linux", reason="ELF test")
@pytest.mark.parametrize(("name", "accepted"), [("libggml-cpu-haswell.so", True), ("libggml-cpu-x64.so", False)])
def test_the_baseline_cpu_variant_keeps_to_x86_64_v2(tmp_path, name, accepted):
    # ggml falls back to the x64 variant on any x86-64 CPU; only the optimized ones may need more.
    for tool in ("gcc", "readelf", "ldd"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} required for native packaging test")
    (tmp_path / "module.c").write_text("int answer(void) { return 42; }\n")
    (tmp_path / "isa.S").write_text(
        '.section .note.gnu.property,"a"\n.p2align 3\n'
        '.long 4,16,5\n.asciz "GNU"\n.p2align 3\n'
        '.long 0xc0008002,4,4,0\n'
        '.section .note.GNU-stack,"",@progbits\n'
    )
    module = tmp_path / name
    subprocess.run(["gcc", "-shared", "-fPIC", str(tmp_path / "module.c"), str(tmp_path / "isa.S"), "-o", str(module)], check=True)
    check = runpy.run_path(str(ROOT / "packaging/linux.py"))["check_elf"]
    if accepted:
        check(module)
    else:
        with pytest.raises(ValueError, match="exceeds the x86-64-v2 CPU baseline"):
            check(module)


@pytest.mark.skipif(platform.system() != "Linux", reason="ELF test")
def test_relocated_worker_finds_its_bundled_library(tmp_path, monkeypatch):
    for tool in ("gcc", "patchelf", "readelf", "ldd"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} required for native packaging test")
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "library.c").write_text("int answer(void) { return 42; }\n")
    (sources / "worker.c").write_text(
        "int answer(void); int main(void) { return answer() != 42; }\n"
    )
    subprocess.run(
        [
            "gcc",
            "-shared",
            "-fPIC",
            str(sources / "library.c"),
            "-Wl,-soname,libfixture.so",
            "-o",
            str(sources / "libfixture.so"),
        ],
        check=True,
    )
    worker = sources / "worker"
    subprocess.run(
        [
            "gcc",
            str(sources / "worker.c"),
            f"-L{sources}",
            "-lfixture",
            f"-Wl,-rpath,{sources}",
            "-o",
            str(worker),
        ],
        check=True,
    )
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    native = tmp_path / "native"
    linux["bundle"](worker, native)
    assert (native / "libfixture.so").is_file()
    shutil.rmtree(sources)
    relocated = tmp_path / "installed/package/_native"
    relocated.parent.mkdir(parents=True)
    native.rename(relocated)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    linux["check_elf"](relocated / "worker", bundled=True)
    subprocess.run([str(relocated / "worker")], env=dict(os.environ, PATH=""), check=True)
    (relocated / "libfixture.so").unlink()
    with pytest.raises(ValueError, match="Unresolved native dependency"):
        linux["check_elf"](relocated / "worker", bundled=True)


def test_a_bundled_provider_too_old_for_a_system_library_is_an_error(monkeypatch):
    # The loader gives the system library our bundled copy, so its missing version fails the load.
    stderr = ("/native/libggml-hip.so: /native/libstdc++.so.6: version `GLIBCXX_3.4.32' not found "
              "(required by /opt/rocm/lib/libamdhip64.so.7)\n")
    fake_elf(monkeypatch, ["libamdhip64.so.7"], ROCM_CLOSURE, stderr)
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    with pytest.raises(ValueError, match="GLIBCXX_3.4.32"):
        linux["dependencies"](Path("/native/libggml-hip.so"), isolated=True, system=linux["rocm_runtime_libraries"]("10.0"))


def test_readelf_runs_in_the_c_locale(monkeypatch):
    calls = []

    def fake(argv, **kwargs):
        calls.append((argv[0], kwargs.get("env", {}).get("LC_ALL")))
        return " 0x0000000000000001 (NEEDED)             Shared library: [libz.so.1]\n" if "-d" in argv else "GLIBCXX_3.4.30"

    monkeypatch.setattr(subprocess, "check_output", fake)
    monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    assert linux["needed"](Path("/native/worker")) == ["libz.so.1"]
    linux["provides_cxx_runtime"](Path("/native/libstdc++.so.6"))
    assert calls == [("readelf", "C"), ("readelf", "C")]


def test_system_runtime_libraries_must_not_ship_in_the_wheel(tmp_path):
    check = runpy.run_path(str(ROOT / "packaging/check_wheel.py"))["check_unbundled"]
    allowed = runpy.run_path(str(ROOT / "packaging/linux.py"))["rocm_runtime_libraries"]("10.0")
    (tmp_path / "libggml-base.so.1").write_bytes(b"")
    check(tmp_path, allowed)
    (tmp_path / "libamdhip64.so.7").write_bytes(b"")
    with pytest.raises(ValueError, match="must not ship in the wheel: libamdhip64.so.7"):
        check(tmp_path, allowed)


@pytest.mark.parametrize("name", ["libhsa-runtime64.so.1", "libamd_comgr.so.3", "libhipblaslt.so.1", "librocm_smi64.so.1",
                                  "librocsolver.so.0", "libMIOpen.so.1", "libamdhip64.so.6"])
def test_no_rocm_runtime_library_ships_in_the_wheel(tmp_path, name):
    # The list names what the worker links today; whatever else of ROCm a payload pulls in stays out too.
    check = runpy.run_path(str(ROOT / "packaging/check_wheel.py"))["check_unbundled"]
    allowed = runpy.run_path(str(ROOT / "packaging/linux.py"))["rocm_runtime_libraries"]("10.0")
    for module in ("libggml-hip.so", "libggml-base.so.1", "libggml-cpu-x64.so", "libzip.so.5"):
        (tmp_path / module).write_bytes(b"")
    check(tmp_path, allowed)
    (tmp_path / name).write_bytes(b"")
    with pytest.raises(ValueError, match=f"must not ship in the wheel: {name}"):
        check(tmp_path, allowed)


def fixture_wheel(
    tmp_path,
    provenance,
    *,
    local=None,
    tag="py3-none-manylinux_2_34_x86_64",
    libraries=None,
    worker=(),
    notices=None,
):
    """A Linux wheel that check_wheel accepts, with a real $ORIGIN worker built with the extra gcc
    arguments worker; libraries maps a file name in _native/ to its gcc arguments, which the worker
    does not link. A ROCm wheel's notices cover its linked code unless notices replaces them, as
    roots or as roots mapped to their license texts."""
    import json
    import tomllib
    import zipfile

    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    full_version = f"{version}+{local}" if local else version
    build = tmp_path / "fixture-build"
    build.mkdir()
    (build / "main.c").write_text("int main(void) { return 0; }\n")
    (build / "library.c").write_text("int answer(void) { return 42; }\n")
    subprocess.run(["gcc", str(build / "main.c"), "-Wl,-rpath,$ORIGIN", *worker, "-o", str(build / "muse_glimmer_batching_worker")],
                   check=True)
    if notices is None and provenance.get("backend") == "rocm":
        rocm = runpy.run_path(str(ROOT / "packaging/rocm.py"))
        notices = [*rocm["LICENSE_ROOTS"], *rocm["PAYLOAD_LICENSES"]]
    for name, args in (libraries or {}).items():
        subprocess.run(["gcc", "-shared", "-fPIC", str(build / "library.c"), *args, "-o", str(build / name)], check=True)
    wheel = tmp_path / f"muse_inference-{full_version}-{tag}.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in ("muse_glimmer_batching_worker", *(libraries or {})):
            info = zipfile.ZipInfo(f"muse_inference/_native/{name}")
            info.external_attr = 0o755 << 16
            archive.writestr(info, (build / name).read_bytes())
        resources = ["_native/THIRD_PARTY_NOTICES", "_vendor/LICENSE", "_vendor/glimmer/serve_batching.py",
                     "_vendor/llm_server/server.py", "default_config.toml", "models.yaml"]
        resources += [f"tokenizers/{model}/{asset}" for model in ("glimmer_1_0", "glimmer_1_5")
                      for asset in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")]
        for name in resources:
            text = "fixture\n"
            if notices is not None and name == "_native/THIRD_PARTY_NOTICES":
                texts = notices if isinstance(notices, dict) else dict.fromkeys(notices, "text")
                text = "".join(f"--- {root}/LICENSE ---\n\n{body}\n" for root, body in texts.items())
            archive.writestr(f"muse_inference/{name}", text)
        archive.writestr("muse_inference/_vendor/provenance.json", json.dumps({"revision": "c" * 40, **provenance}))
        info = f"muse_inference-{full_version}.dist-info"
        archive.writestr(f"{info}/WHEEL", f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {tag}\n")
        archive.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: muse-inference\nVersion: {full_version}\n")
    return wheel


@pytest.mark.skipif(platform.system() != "Linux", reason="ELF test")
def test_the_wheel_check_covers_libraries_the_worker_does_not_link(tmp_path):
    # Modules that the worker loads at run time are not among its ELF dependencies: the check
    # must still inspect every library the wheel ships.
    for tool in ("gcc", "readelf", "ldd"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} required for native packaging test")
    check = runpy.run_path(str(ROOT / "packaging/check_wheel.py"))["check_wheel"]
    cuda = {"backend": "cuda", "cuda_version": "13.2", "cuda_architectures": "8.0 12.0+PTX"}
    (tmp_path / "good").mkdir()
    check(fixture_wheel(tmp_path / "good", cuda, libraries={"libmodule.so": ["-Wl,-rpath,$ORIGIN"]}))
    (tmp_path / "bad").mkdir()
    with pytest.raises(ValueError, match=r"must use only \$ORIGIN: .*libmodule.so"):
        check(fixture_wheel(tmp_path / "bad", cuda, libraries={"libmodule.so": ["-Wl,-rpath,/opt/build/lib"]}))


@pytest.fixture
def rocm_wheel(tmp_path):
    """Build ROCm fixture wheels whose HIP module links a stand-in ROCm runtime that the host lacks."""
    for tool in ("gcc", "readelf", "ldd"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} required for native packaging test")
    runtime = tmp_path / "rocm"
    runtime.mkdir()
    (runtime / "hip.c").write_text("int hipInit(unsigned flags) { return flags; }\n")
    subprocess.run(["gcc", "-shared", "-fPIC", str(runtime / "hip.c"), "-Wl,-soname,libamdhip64.so.7",
                    "-o", str(runtime / "libamdhip64.so.7")], check=True)
    hip = ["-Wl,-rpath,$ORIGIN", f"-L{runtime}", "-Wl,--no-as-needed", "-l:libamdhip64.so.7"]
    provenance = {"backend": "rocm", "rocm_version": "10.0", "gpu_targets": "gfx942", "ggml_backend_dl": True}
    builds = iter(range(100))

    def build(modules=("libggml-cpu-x64.so", "libggml-hip.so"), *, linked=(), worker=False, **kwargs):
        directory = tmp_path / f"wheel-{next(builds)}"
        directory.mkdir()
        libraries = {name: hip if name == "libggml-hip.so" or name in linked else ["-Wl,-rpath,$ORIGIN"] for name in modules}
        return fixture_wheel(directory, provenance, local="rocm10.0", libraries=libraries, worker=hip[1:] if worker else (),
                             **kwargs)

    return build


@pytest.mark.skipif(platform.system() != "Linux", reason="ELF test")
def test_only_the_hip_module_may_link_the_rocm_runtime(rocm_wheel):
    check = runpy.run_path(str(ROOT / "packaging/check_wheel.py"))["check_wheel"]
    check(rocm_wheel())
    # Linked directly to the runtime, the worker would exit 127 on a host without ROCm.
    with pytest.raises(ValueError, match="Unresolved native dependency: libamdhip64.so.7 .*muse_glimmer_batching_worker"):
        check(rocm_wheel(worker=True))
    with pytest.raises(ValueError, match="Unresolved native dependency: libamdhip64.so.7 .*libggml-cpu-x64.so"):
        check(rocm_wheel(linked=["libggml-cpu-x64.so"]))


@pytest.mark.skipif(platform.system() != "Linux", reason="ELF test")
def test_the_wheel_check_requires_the_rocm_modules_and_notices(rocm_wheel):
    check = runpy.run_path(str(ROOT / "packaging/check_wheel.py"))["check_wheel"]
    with pytest.raises(ValueError, match="runtime-loaded ggml modules: libggml-hip.so"):
        check(rocm_wheel(modules=["libggml-cpu-x64.so"]))
    with pytest.raises(ValueError, match="notices differ from its contents"):
        check(rocm_wheel(notices=["third-party/flatcc"]))
    rocm = runpy.run_path(str(ROOT / "packaging/rocm.py"))
    texts = dict.fromkeys([*rocm["LICENSE_ROOTS"], *rocm["PAYLOAD_LICENSES"]], "text")
    with pytest.raises(ValueError, match="empty license texts: libzip/LICENSE"):
        check(rocm_wheel(notices={**texts, "libzip": " "}))


@pytest.mark.parametrize(("report", "error"), [
    ('{"schema": 1, "devices": [{"type": "cpu"}]}', None),
    ('{"schema": 1, "devices": [{"type": "gpu"}]}', "reports no CPU device"),
    (None, "reports no CPU device"),
])
def test_the_installed_rocm_worker_reports_a_cpu_without_rocm(tmp_path, monkeypatch, report, error):
    from muse_inference import resources
    from muse_inference import runtime as installed

    check = runpy.run_path(str(ROOT / "packaging/check_wheel.py"))["INSTALLED_DEVICE_CHECK"]
    worker = tmp_path / "muse_glimmer_batching_worker"
    # A worker linked to an absent ROCm runtime fails to load: the loader exits 127.
    worker.write_text("#!/bin/sh\n" + (f"echo '{report}'\n" if report else "exit 127\n"))
    worker.chmod(0o755)
    monkeypatch.setattr(installed, "native_dir", lambda: tmp_path)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/rocm/lib")
    for backend in ("cuda", "rocm"):
        monkeypatch.setattr(resources, "installed_backend", lambda: backend)
        if error and backend == "rocm":
            with pytest.raises(AssertionError, match=error):
                exec(check, {"workers": {worker.name}})
        else:
            exec(check, {"workers": {worker.name}})


@pytest.mark.parametrize(("spec", "expected"), [
    (
        "8.0 8.6 8.9 9.0 10.0 12.0+PTX",
        (frozenset({"sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120"}), frozenset({"sm_120"})),
    ),
    ("8.0;9.0a;12.0a+PTX", (frozenset({"sm_80", "sm_90a", "sm_120a"}), frozenset({"sm_120a"}))),
    ("8.0+PTX", (frozenset({"sm_80"}), frozenset({"sm_80"}))),
])
def test_parse_cuda_architectures_valid(spec, expected):
    parse = runpy.run_path(str(ROOT / "packaging/linux.py"))["parse_cuda_architectures"]
    assert parse(spec) == expected


@pytest.mark.parametrize("spec", ["", "   ", "native", "all", "sm_80", "8.0+ptx", "8.10", None])
def test_parse_cuda_architectures_rejects_invalid(spec):
    parse = runpy.run_path(str(ROOT / "packaging/linux.py"))["parse_cuda_architectures"]
    with pytest.raises(ValueError, match="Invalid CUDA architecture"):
        parse(spec)


def test_find_cuobjdump_prefers_cuda_home(tmp_path, monkeypatch):
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    toolkit = tmp_path / "cuda-13.2"
    tool = toolkit / "bin/cuobjdump"
    tool.parent.mkdir(parents=True)
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(0o755)
    monkeypatch.setenv("CUDA_HOME", str(toolkit))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    assert linux["find_cuobjdump"]() == str(tool)


def test_cuda_device_code_parses_cuobjdump_output(monkeypatch):
    calls = []
    sample = "\n".join([
        "ELF file    1: libaoti_cuda_shims.1.sm_80.cubin",
        "ELF file    2: libaoti_cuda_shims.2.sm_90a.cubin",
        "PTX file    1: libaoti_cuda_shims.1.sm_120a.ptx",
        "ELF file    3: libaoti_cuda_shims.3.sm_120a.cubin",
        "cuobjdump info    : trailing info line",
    ])

    def fake_output(argv, **kwargs):
        calls.append((argv, kwargs.get("env", {}).get("LC_ALL")))
        return sample

    monkeypatch.setattr(subprocess, "check_output", fake_output)
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    monkeypatch.setitem(linux["cuda_device_code"].__globals__, "find_cuobjdump", lambda: "/cuda/bin/cuobjdump")
    cubins, ptxs = linux["cuda_device_code"](Path("libaoti_cuda_shims.so"))
    assert cubins == {"sm_80": 1, "sm_90a": 1, "sm_120a": 1}
    assert ptxs == {"sm_120a": 1}
    assert calls == [(["/cuda/bin/cuobjdump", "--all-fatbin", "--list-elf", "--list-ptx", "libaoti_cuda_shims.so"], "C")]


def _fake_cuobjdump_output(containers):
    lines = []
    elf_idx = 0
    ptx_idx = 0
    for cubins, ptxs in containers:
        for arch in cubins:
            elf_idx += 1
            lines.append(f"ELF file {elf_idx:4d}: libaoti_cuda_shims.{elf_idx}.{arch}.cubin")
        for arch in ptxs:
            ptx_idx += 1
            lines.append(f"PTX file {ptx_idx:4d}: libaoti_cuda_shims.{ptx_idx}.{arch}.ptx")
    if not lines:
        lines.append("cuobjdump info    : File does not contain device code")
    return "\n".join(lines) + "\n"


@pytest.mark.skipif(platform.system() != "Linux", reason="ELF test")
def test_cuda_wheel_check_verifies_provenance_and_cuobjdump_architectures(tmp_path, monkeypatch):
    for tool in ("gcc", "readelf", "ldd"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} required for native packaging test")
    toolkit = tmp_path / "cuda"
    cuobjdump = toolkit / "bin/cuobjdump"
    cuobjdump.parent.mkdir(parents=True)
    output_file = tmp_path / "cuobjdump.out"
    cuobjdump.write_text(f"#!/bin/sh\ncat '{output_file}'\n")
    cuobjdump.chmod(0o755)
    monkeypatch.setenv("CUDA_HOME", str(toolkit))
    monkeypatch.delenv("CUDA_PATH", raising=False)

    check = runpy.run_path(str(ROOT / "packaging/check_wheel.py"))["check_wheel"]
    full_spec = "8.0 8.6 8.9 9.0 10.0 12.0+PTX"
    all_cubins = ("sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120")
    shims = {"libaoti_cuda_shims.so": ["-Wl,-rpath,$ORIGIN"]}

    # Complete portable manylinux wheel passes.
    output_file.write_text(_fake_cuobjdump_output([(all_cubins, ("sm_120",)), (all_cubins, ("sm_120",))]))
    (tmp_path / "good").mkdir()
    check(fixture_wheel(
        tmp_path / "good",
        {"backend": "cuda", "cuda_version": "13.2", "cuda_architectures": full_spec},
        libraries=shims,
    ))

    # Portable manylinux wheel built with native or missing cuda_architectures is rejected.
    output_file.write_text(_fake_cuobjdump_output([(("sm_80",), ())]))
    for case, archs in (("native", "native"), ("missing", None)):
        (tmp_path / case).mkdir()
        prov = {"backend": "cuda", "cuda_version": "13.2"}
        if archs is not None:
            prov["cuda_architectures"] = archs
        with pytest.raises(ValueError, match="Portable CUDA wheels require explicit cuda_architectures"):
            check(fixture_wheel(tmp_path / case, prov, libraries=shims))

    # Portable manylinux wheel without a +PTX fallback is rejected.
    output_file.write_text(_fake_cuobjdump_output([(("sm_80", "sm_86"), ())]))
    (tmp_path / "no-ptx-spec").mkdir()
    with pytest.raises(ValueError, match=r"require a \+PTX fallback"):
        check(fixture_wheel(
            tmp_path / "no-ptx-spec",
            {"backend": "cuda", "cuda_version": "13.2", "cuda_architectures": "8.0 8.6"},
            libraries=shims,
        ))

    # Provenance claims full arch list, but libaoti_cuda_shims.so has only sm_80 cubins and no PTX.
    output_file.write_text(_fake_cuobjdump_output([(("sm_80",), ()), (("sm_80",), ())]))
    (tmp_path / "sm80-only").mkdir()
    with pytest.raises(
        ValueError,
        match="missing cubins: sm_86, sm_89, sm_90, sm_100, sm_120; missing PTX: compute_120",
    ):
        check(fixture_wheel(
            tmp_path / "sm80-only",
            {"backend": "cuda", "cuda_version": "13.2", "cuda_architectures": full_spec},
            libraries=shims,
        ))

    # Partial translation-unit mismatch (2nd TU missing sm_120 cubin and PTX) is caught.
    output_file.write_text(
        _fake_cuobjdump_output([(all_cubins, ("sm_120",)), (("sm_80", "sm_86", "sm_89", "sm_90", "sm_100"), ())])
    )
    (tmp_path / "partial-tu").mkdir()
    with pytest.raises(
        ValueError,
        match=r"libaoti_cuda_shims\.so does not match .*missing cubins: sm_120; missing PTX: compute_120",
    ):
        check(fixture_wheel(
            tmp_path / "partial-tu",
            {"backend": "cuda", "cuda_version": "13.2", "cuda_architectures": full_spec},
            libraries=shims,
        ))

    # Stripped libaoti_cuda_shims.so with no device code fails.
    output_file.write_text(_fake_cuobjdump_output([]))
    (tmp_path / "no-fatbin").mkdir()
    with pytest.raises(ValueError, match="contains no device code: libaoti_cuda_shims.so"):
        check(fixture_wheel(
            tmp_path / "no-fatbin",
            {"backend": "cuda", "cuda_version": "13.2", "cuda_architectures": full_spec},
            libraries=shims,
        ))

    # Local raw linux_x86_64 wheels built with native architectures stay allowed for source installs.
    output_file.write_text(_fake_cuobjdump_output([(("sm_80",), ())]))
    (tmp_path / "local-native").mkdir()
    check(fixture_wheel(
        tmp_path / "local-native",
        {"backend": "cuda", "cuda_version": "13.2", "cuda_architectures": "native"},
        tag="py3-none-linux_x86_64",
        libraries=shims,
    ))
