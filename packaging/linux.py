# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Bundle the Linux worker's ELF dependencies with paths relative to the wheel."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

SYSTEM_LIBRARIES = {
    "libc.so.6",
    "libm.so.6",
    "libdl.so.2",
    "libpthread.so.0",
    "librt.so.1",
    "ld-linux-x86-64.so.2",
}
# The NVIDIA driver provides libcuda; only a CUDA wheel may load it from the system.
CUDA_DRIVER_LIBRARIES = frozenset({"libcuda.so.1"})
# The ROCm runtime comes from the system or AMD's runtime wheels and is never bundled.
# Its sonames follow the release line; ROCm 10.0's runtime packages keep the 7.x sonames.
ROCM_RUNTIME_LIBRARIES = {
    "6": frozenset({"libamdhip64.so.6", "libhipblas.so.2", "librocblas.so.4"}),
    "7": frozenset({"libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5"}),
}
ROCM_SONAMES = {"6": "6", "7": "7", "10": "7"}
CXX_RUNTIME_LIBRARIES = {"libstdc++.so.6", "libgcc_s.so.1"}
CXX_RUNTIME_VERSION = "GLIBCXX_3.4.30"
CUDA_FATBIN_SECTIONS = frozenset({".nv_fatbin", "__nv_relfatbin"})
CUDA_FATBIN_MAGIC = 0xBA55ED50
CUDA_FATBIN_KIND_PTX = 1
CUDA_FATBIN_KIND_ELF = 2


def parse_cuda_architectures(spec: str) -> tuple[frozenset[int], frozenset[int]]:
    """Parse a TORCH_CUDA_ARCH_LIST string into required cubin and PTX SM numbers."""
    if not isinstance(spec, str):
        raise ValueError(f"Invalid CUDA architecture list: {spec!r}")
    tokens = [token for token in re.split(r"[\s;]+", spec.strip()) if token]
    if not tokens:
        raise ValueError(f"Invalid CUDA architecture list: {spec!r}")
    cubins: set[int] = set()
    ptxs: set[int] = set()
    for token in tokens:
        match = re.fullmatch(r"(\d+)\.(\d)(?:[af])?(\+PTX)?", token)
        if not match:
            raise ValueError(f"Invalid CUDA architecture entry {token!r} in {spec!r}")
        arch = int(match[1]) * 10 + int(match[2])
        cubins.add(arch)
        if match[3]:
            ptxs.add(arch)
    return frozenset(cubins), frozenset(ptxs)


def cuda_fatbins(binary: Path) -> list[tuple[frozenset[int], frozenset[int]]]:
    """Return (cubin_archs, ptx_archs) for each CUDA fatbin container in an x86_64 ELF."""
    data = binary.read_bytes()
    if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01":
        return []
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    if e_shoff == 0 or e_shentsize < 64:
        return []
    if e_shoff + e_shentsize > len(data):
        raise ValueError(f"Truncated ELF section table: {binary}")
    if e_shnum == 0:
        e_shnum = struct.unpack_from("<Q", data, e_shoff + 32)[0]
    if e_shstrndx == 0xFFFF:
        e_shstrndx = struct.unpack_from("<I", data, e_shoff + 44)[0]
    if e_shnum == 0 or e_shoff + e_shnum * e_shentsize > len(data) or e_shstrndx >= e_shnum:
        raise ValueError(f"Invalid ELF section header table: {binary}")

    shstr_ent = e_shoff + e_shstrndx * e_shentsize
    shstr_off, shstr_size = struct.unpack_from("<QQ", data, shstr_ent + 24)
    if shstr_off + shstr_size > len(data):
        raise ValueError(f"Truncated ELF section string table: {binary}")
    shstr = data[shstr_off : shstr_off + shstr_size]

    containers: list[tuple[frozenset[int], frozenset[int]]] = []
    for index in range(e_shnum):
        ent = e_shoff + index * e_shentsize
        sh_name, sh_type, _, _, sh_off, sh_size = struct.unpack_from("<IIQQQQ", data, ent)
        if sh_type == 8 or sh_name >= len(shstr):
            continue
        nul = shstr.find(b"\x00", sh_name)
        name = shstr[sh_name : len(shstr) if nul < 0 else nul].decode("ascii", "replace")
        if name not in CUDA_FATBIN_SECTIONS:
            continue
        if sh_off + sh_size > len(data):
            raise ValueError(f"Truncated {name} section in {binary}")
        pos, end = sh_off, sh_off + sh_size
        while pos < end:
            while pos + 4 <= end and struct.unpack_from("<I", data, pos)[0] == 0:
                pos += 4
            if pos == end:
                break
            if pos + 16 > end:
                if not any(data[pos:end]):
                    break
                raise ValueError(f"Truncated CUDA fatbin container in {binary}")
            magic, version, header_size, payload_size = struct.unpack_from("<IHHQ", data, pos)
            if magic != CUDA_FATBIN_MAGIC or version != 1 or header_size < 16 or pos + header_size + payload_size > end:
                raise ValueError(f"Unsupported CUDA fatbin container in {binary}")
            mpos = pos + header_size
            mend = mpos + payload_size
            cubins: set[int] = set()
            ptxs: set[int] = set()
            while mpos < mend:
                if mpos + 32 > mend:
                    raise ValueError(f"Truncated CUDA fatbin member in {binary}")
                kind, _, m_header_size, padded_size = struct.unpack_from("<HHIQ", data, mpos)
                if m_header_size < 32 or mpos + m_header_size + padded_size > mend:
                    raise ValueError(f"Invalid CUDA fatbin member header in {binary}")
                arch = struct.unpack_from("<I", data, mpos + 28)[0]
                if kind == CUDA_FATBIN_KIND_ELF:
                    cubins.add(arch)
                elif kind == CUDA_FATBIN_KIND_PTX:
                    ptxs.add(arch)
                mpos += m_header_size + padded_size
            containers.append((frozenset(cubins), frozenset(ptxs)))
            pos = mend
    return containers


def readelf(*args: str) -> str:
    """readelf output in the C locale: its labels, which we parse, are translated otherwise."""
    return subprocess.check_output(["readelf", *args], text=True, env={**os.environ, "LC_ALL": "C"})


def provides_cxx_runtime(library: Path) -> bool:
    versions = readelf("--version-info", str(library))
    return CXX_RUNTIME_VERSION in versions


def check_cxx_runtime(library: Path) -> None:
    if not provides_cxx_runtime(library):
        raise ValueError(
            f"CUDA AOTI models require {CXX_RUNTIME_VERSION}; {library} does not provide it. "
            "Set MUSE_INFERENCE_CXX_RUNTIME_DIR to a GCC 12+ runtime directory."
        )


def rocm_runtime_libraries(version: str) -> frozenset[str]:
    line = ROCM_SONAMES.get(version.split(".")[0])
    if line is None:
        raise ValueError(f"Unknown runtime library names for ROCm {version}")
    return ROCM_RUNTIME_LIBRARIES[line]


def needed(binary: Path) -> list[str]:
    dynamic = readelf("-d", str(binary))
    return re.findall(r"\(NEEDED\)\s+Shared library: \[(.+?)\]", dynamic)


def dependencies(
    binary: Path, *, isolated: bool = False, system: set[str] | frozenset[str] = frozenset()
) -> dict[str, Path]:
    """Where the loader finds the libraries this binary needs directly, except system ones.

    Bundling and checks follow these edges file by file, never into a system library, so
    the libraries a system ROCm or CUDA install pulls in never count as the wheel's own.
    """
    system = SYSTEM_LIBRARIES | system
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env.pop("LD_PRELOAD", None)
    if isolated:
        env.pop("LD_LIBRARY_PATH", None)
    result = subprocess.run(
        ["ldd", str(binary)], env=env, capture_output=True, text=True, check=True
    )
    home = binary.resolve().parent
    for line in (result.stdout + "\n" + result.stderr).splitlines():
        if re.search(r"\bversion .+? not found\b", line):
            found = re.search(r"(\S+): version .+? not found \(required by (.+?)\)", line)
            # A system library's own requirements are the system's, unless the library that
            # fails them is one we bundle: the loader shares one copy of each soname.
            if found and Path(found[2]).resolve().parent != home and not (
                "/" in found[1] and Path(found[1]).resolve().parent == home
            ):
                continue
            raise ValueError(f"Unresolved native symbol version for {binary}: {line.strip()}")
    resolved = dict(re.findall(r"^\s*(\S+) => (/.+?) \(0x", result.stdout, re.MULTILINE))
    libraries = {}
    for name in needed(binary):
        if name in system:
            continue
        if name not in resolved:
            raise ValueError(f"Unresolved native dependency: {name} ({binary})")
        libraries[name] = Path(resolved[name])
    return libraries


# The CPU variant ggml falls back to on any x86-64 CPU, which must keep to the baseline.
BASELINE_CPU_VARIANT = "libggml-cpu-x64.so"


def cpu_variant(binary: Path) -> bool:
    """ggml loads an optimized CPU variant only on CPUs that support it, so it may exceed the baseline."""
    return re.fullmatch(r"libggml-cpu-[a-z0-9_]+\.so", binary.name) is not None and binary.name != BASELINE_CPU_VARIANT


def check_elf(
    binary: Path, *, bundled: bool = False, system: set[str] | frozenset[str] = frozenset()
) -> None:
    header = readelf("-h", str(binary))
    if "Advanced Micro Devices X86-64" not in header or "ELF64" not in header:
        raise ValueError(f"Expected an x86_64 ELF binary: {binary}")
    notes = "" if cpu_variant(binary) else readelf("--notes", str(binary))
    isa = re.findall(r"x86 ISA needed: ([^\n]+)", notes)
    if any(re.search(r"x86-64-v[3-9]", value) for value in isa):
        raise ValueError(f"Native payload exceeds the x86-64-v2 CPU baseline: {binary}")
    # Older readelf versions print GNU_PROPERTY_X86_ISA_1_NEEDED as raw bytes.
    for value in re.findall(r"type 0xc0008002 data: ([0-9a-fA-F ]+)", notes):
        if int.from_bytes(bytes.fromhex(value), "little") & ~3:
            raise ValueError(f"Native payload exceeds the x86-64-v2 CPU baseline: {binary}")
    libraries = dependencies(binary, isolated=bundled, system=system)
    if bundled:
        for name, path in libraries.items():
            if path.resolve().parent != binary.resolve().parent:
                raise ValueError(f"Unbundled native dependency: {name} => {path}")
        dynamic = readelf("-d", str(binary))
        paths = re.findall(r"\((?:RUNPATH|RPATH)\).*?\[(.*?)\]", dynamic)
        if paths != ["$ORIGIN"]:
            raise ValueError(f"Native runtime must use only $ORIGIN: {binary} ({paths})")


def bundle(
    worker: Path,
    native: Path,
    *,
    modules: list[Path] | tuple[Path, ...] = (),
    system: set[str] | frozenset[str] = CUDA_DRIVER_LIBRARIES,
) -> list[Path]:
    """Copy the worker, the modules it loads at run time and their dependencies."""
    check_elf(worker, system=system)
    native.mkdir(parents=True, exist_ok=True)
    pending = {worker.name: worker, **{module.name: module for module in modules}, **dependencies(worker, system=system)}
    runtime = os.environ.get("MUSE_INFERENCE_CXX_RUNTIME_DIR")
    runtime = Path(runtime).expanduser().resolve() if runtime else None
    copied = {}
    while pending:
        name, original = pending.popitem()
        if runtime and name in CXX_RUNTIME_LIBRARIES:
            original = runtime / name
            if not original.is_file():
                raise ValueError(f"Missing C++ runtime library: {original}")
        if name in copied:
            if copied[name].resolve() != original.resolve():
                raise ValueError(f"Conflicting native libraries named {name}")
            continue
        if name.startswith(("libtorch", "libc10", "libpython")):
            raise ValueError(f"Worker must run without PyTorch or Python shared libraries: {name}")
        if name == "libstdc++.so.6":
            check_cxx_runtime(original)
        copied[name] = original
        shutil.copy2(original, native / name)
        pending.update(dependencies(original, system=system))
    for name in copied:
        subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", str(native / name)], check=True)
    for name in copied:
        check_elf(native / name, bundled=True, system=system)
    return list(copied.values())
