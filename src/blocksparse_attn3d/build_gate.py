"""Offline build gate for the native engine.

Only host code is compiled and run.  Device stages are planned as exact command
lines and always reported as DEVICE_NOT_EXECUTED, even if device tools exist.
Commands are relative to the native directory, so reports carry no host paths.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from blocksparse_attn3d.comparators import canonical_json_bytes
from blocksparse_attn3d.quant_reference import QuantMode

HOST_SOURCE = "src/host_engine.cpp"


def _resolve_default_native_root() -> Path:
    """The checkout's native directory, else the copy bundled in a wheel."""
    module = Path(__file__).resolve()
    checkout, bundled = module.parents[2] / "native", module.parent / "_native"
    if all((checkout / name).is_file() for name in ("CMakeLists.txt", HOST_SOURCE)):
        return checkout
    return bundled if (bundled / "CMakeLists.txt").is_file() else checkout


NATIVE_ROOT = _resolve_default_native_root()
CUDA_SOURCE = "src/bsa_kernel.cu"
NATIVE_SOURCES = (
    "include/bsa/abi.h",
    "include/bsa/arch_traits.hpp",
    "include/bsa/attention_core.hpp",
    CUDA_SOURCE,
    HOST_SOURCE,
)
HOST_COMPILERS = ("g++", "clang++", "c++")
SANITIZER_EXIT_CODE = 86
SANITIZER_ENV = {
    "ASAN_OPTIONS": f"detect_leaks=0:exitcode={SANITIZER_EXIT_CODE}",
    "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
}


class StageId(StrEnum):
    HOST_BUILD = "HOST_BUILD"
    HOST_SANITIZER = "HOST_SANITIZER"
    SEEDED_DEFECT = "SEEDED_DEFECT"
    LEAK_CHECK = "LEAK_CHECK"
    CUDA_COMPILE = "CUDA_COMPILE"
    DEVICE_EXECUTION = "DEVICE_EXECUTION"
    COMPUTE_SANITIZER = "COMPUTE_SANITIZER"


class StageStatus(StrEnum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    TOOLCHAIN_ABSENT = "TOOLCHAIN_ABSENT"
    DEFERRED_UNDER_TRACE = "DEFERRED_UNDER_TRACE"
    DEVICE_NOT_EXECUTED = "DEVICE_NOT_EXECUTED"


class GateVerdict(StrEnum):  # says nothing about a GPU
    HOST_VERIFIED = "HOST_VERIFIED"
    FAILED = "FAILED"


class HostVariant(StrEnum):  # values are output file names
    LIBRARY = "libbsa_host.so"
    SELF_CHECK = "bsa_selfcheck"
    SEEDED_SELF_CHECK = "bsa_selfcheck_seeded"


class TargetArch(StrEnum):
    SM_86 = "sm_86"
    SM_89 = "sm_89"
    SM_120 = "sm_120"
    SM_90A = "sm_90a"
    SM_100A = "sm_100a"


class MmaPath(StrEnum):  # in the order of the native enum
    WARP_SYNC = "mma.sync"
    WGMMA = "wgmma"
    TCGEN05 = "tcgen05"


@dataclass(frozen=True)
class ArchTraits:  # mirrors arch_traits.hpp, which records the evidence
    number: int
    mma_path: MmaPath
    quant_modes: frozenset[QuantMode]


_ALL_QUANT = frozenset(QuantMode)

ARCH_TRAITS: dict[TargetArch, ArchTraits] = {
    TargetArch.SM_86: ArchTraits(86, MmaPath.WARP_SYNC, frozenset({QuantMode.INT8})),
    TargetArch.SM_89: ArchTraits(89, MmaPath.WARP_SYNC, _ALL_QUANT),
    TargetArch.SM_120: ArchTraits(120, MmaPath.WARP_SYNC, _ALL_QUANT),
    TargetArch.SM_90A: ArchTraits(90, MmaPath.WGMMA, _ALL_QUANT),
    TargetArch.SM_100A: ArchTraits(100, MmaPath.TCGEN05, _ALL_QUANT),
}

Command = tuple[str, ...]

_SANITIZE: Command = (
    *("-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined"),
    *("-fno-sanitize-recover=all", "-DBSA_SELFCHECK"),
)
_VARIANT_FLAGS: dict[HostVariant, Command] = {
    HostVariant.LIBRARY: ("-shared", "-fPIC", "-fvisibility=hidden"),
    HostVariant.SELF_CHECK: _SANITIZE,
    HostVariant.SEEDED_SELF_CHECK: (*_SANITIZE, "-DBSA_SELFCHECK_SEEDED_OOB"),
}


@dataclass(frozen=True)
class HostCompiler:
    name: str
    executable: str
    version: str


@dataclass(frozen=True)
class StageRecord:
    stage: StageId
    status: StageStatus
    commands: tuple[Command, ...]


@dataclass(frozen=True)
class BuildGateReport:
    verdict: GateVerdict
    stages: dict[StageId, StageRecord]
    library_path: Path  # exists only if HOST_BUILD passed
    summary_path: Path
    manifest_path: Path
    diagnostics: str  # raw tool output; may name host paths, unlike the JSON


def optimization_flag(opt_level: int) -> str:
    if type(opt_level) is not int:
        raise ValueError("opt_level must be an integer")
    if opt_level not in range(4):
        raise ValueError("opt_level must be between 0 and 3")
    return f"-O{opt_level}"


def host_flags(variant: HostVariant, opt_level: int) -> Command:
    """Contraction stays off so that FP32 results do not depend on the CPU."""
    return (
        "-std=c++20",
        optimization_flag(opt_level),
        *("-Wall", "-Wextra", "-Wpedantic", "-Werror", "-ffp-contract=off"),
        *_VARIANT_FLAGS[variant],
        *("-I", "include"),
    )


def host_command(compiler: str, variant: HostVariant, opt_level: int, output: str) -> Command:
    return (compiler, *host_flags(variant, opt_level), HOST_SOURCE, "-o", output)


def nvcc_commands(arch: TargetArch, opt_level: int) -> tuple[Command, Command]:
    """The engine library, and the self-check that compares device with host output."""
    common = (
        *("nvcc", "-std=c++20", optimization_flag(opt_level), "--Werror", "all-warnings"),
        "-Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off,-fPIC",
        *(f"-arch={arch.value}", f"-DBSA_TARGET_ARCH={ARCH_TRAITS[arch].number}"),
        *("-I", "include", CUDA_SOURCE, HOST_SOURCE),
    )
    library = (*common, "-shared", "-o", f"libbsa_cuda_{arch.value}.so")
    check = ("-DBSA_SELFCHECK", "-DBSA_SELFCHECK_CUDA", "-o", f"bsa_cuda_selfcheck_{arch.value}")
    return library, (*common, *check)


def _device_stages(opt_level: int) -> list[StageRecord]:
    checks = [f"./bsa_cuda_selfcheck_{arch.value}" for arch in TargetArch]
    sanitizer = ("compute-sanitizer", "--error-exitcode", "1", "--tool")
    plans: dict[StageId, tuple[Command, ...]] = {
        StageId.CUDA_COMPILE: tuple(
            command for arch in TargetArch for command in nvcc_commands(arch, opt_level)
        ),
        StageId.DEVICE_EXECUTION: tuple((check,) for check in checks),
        StageId.COMPUTE_SANITIZER: tuple(
            (*sanitizer, tool, check) for check in checks for tool in ("memcheck", "racecheck")
        ),
    }
    absent = StageStatus.DEVICE_NOT_EXECUTED
    return [StageRecord(stage, absent, commands) for stage, commands in plans.items()]


def _run(command: Command, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    capture = {"capture_output": True, "text": True, "errors": "replace"}
    return subprocess.run(command, cwd=cwd, env=env, timeout=150, check=False, **capture)


def discover_host_compiler() -> HostCompiler | None:
    for name in HOST_COMPILERS:
        executable = shutil.which(name)
        if executable is not None:
            result = _run((executable, "--version"), Path.cwd(), dict(os.environ))
            return HostCompiler(name, executable, result.stdout.partition("\n")[0])
    return None


def build_manifest(native_root: Path, compiler: HostCompiler | None, opt_level: int) -> bytes:
    """Canonical JSON over source bytes, compiler version and flags; nothing else."""
    payload = {
        "compiler": None if compiler is None else [compiler.name, compiler.version],
        "flags": {variant.value: host_flags(variant, opt_level) for variant in HostVariant},
        "opt_level": opt_level,
        "schema": "build-manifest-v1",
        "sources": [
            [f"native/{name}", hashlib.sha256((native_root / name).read_bytes()).hexdigest()]
            for name in sorted(NATIVE_SOURCES)
        ],
    }
    return canonical_json_bytes(payload)


# The variant built by each host stage; if it is run, the exit code and output it must give.
_HOST_STAGES = {
    StageId.HOST_BUILD: (HostVariant.LIBRARY, None),
    StageId.HOST_SANITIZER: (HostVariant.SELF_CHECK, (0, "BSA_SELFCHECK_OK")),
    StageId.SEEDED_DEFECT: (
        HostVariant.SEEDED_SELF_CHECK,
        (SANITIZER_EXIT_CODE, "AddressSanitizer: heap-buffer-overflow"),
    ),
}


def _build_and_judge(
    compiler: HostCompiler, stage: StageId, opt_level: int, root: Path, build_dir: Path
) -> tuple[StageStatus, str]:
    variant, expected = _HOST_STAGES[stage]
    outcome = (StageStatus.FAILED, StageStatus.PASSED)
    product = str(build_dir / variant.value)
    command = host_command(compiler.executable, variant, opt_level, product)
    build = _run(command, root, dict(os.environ) | {"TMPDIR": str(build_dir)})
    if build.returncode != 0 or expected is None:
        return outcome[build.returncode == 0], build.stderr
    result = _run((product,), build_dir, SANITIZER_ENV)
    output = result.stdout + result.stderr
    return outcome[(result.returncode, expected[1] in output) == (expected[0], True)], output


def run_build_gate(opt_level: int = 2, native_root: Path = NATIVE_ROOT) -> BuildGateReport:
    """Build and self-check the host engine in a fresh directory under TMPDIR."""
    optimization_flag(opt_level)
    root = native_root.resolve()
    scratch = Path(os.environ.get("TMPDIR") or tempfile.gettempdir()).resolve()
    if scratch.is_relative_to(root.parent):
        raise ValueError("build output must stay outside the source tree")
    build_dir = Path(tempfile.mkdtemp(prefix="bsa_build_", dir=scratch))

    compiler = discover_host_compiler()
    name = HOST_COMPILERS[0] if compiler is None else compiler.name
    outcomes = [(StageStatus.TOOLCHAIN_ABSENT, "")] * len(_HOST_STAGES)
    if compiler is not None:
        # The variants are independent; map keeps the stage order.
        with ThreadPoolExecutor(len(_HOST_STAGES)) as pool:
            outcomes = list(pool.map(
                lambda stage: _build_and_judge(compiler, stage, opt_level, root, build_dir),
                _HOST_STAGES,
            ))
    host, diagnostics = [], "".join(output for _, output in outcomes)
    for (stage, (variant, expected)), (status, _) in zip(
        _HOST_STAGES.items(), outcomes, strict=True
    ):
        commands = [host_command(name, variant, opt_level, variant.value)]
        commands += [(f"./{variant.value}",)] * (expected is not None)
        host.append(StageRecord(stage, status, tuple(commands)))
    passed = all(record.status is StageStatus.PASSED for record in host)
    verdict = (GateVerdict.FAILED, GateVerdict.HOST_VERIFIED)[passed]
    # LeakSanitizer cannot run under ptrace.
    host.append(StageRecord(StageId.LEAK_CHECK, StageStatus.DEFERRED_UNDER_TRACE, ()))
    stages = {record.stage: record for record in [*host, *_device_stages(opt_level)]}
    manifest = build_manifest(root, compiler, opt_level)
    summary = {
        "implemented_path": "generic scalar FP32, on every target",
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "opt_level": opt_level,
        "sanitizer_environment": SANITIZER_ENV,
        "schema": "build-gate-v1",
        "stages": {stage.value: asdict(record) for stage, record in stages.items()},
        "unimplemented_dtypes": ["BF16", "FP16", *sorted(QuantMode)],
        "unimplemented_paths": [
            {"arch": arch.value, "path": traits.mma_path.value}
            for arch, traits in ARCH_TRAITS.items()
        ],
        "verdict": verdict.value,
    }
    summary_path = build_dir / "build_summary.json"
    manifest_path = build_dir / "build_manifest.json"
    summary_path.write_bytes(canonical_json_bytes(summary))
    manifest_path.write_bytes(manifest)
    library_path = build_dir / HostVariant.LIBRARY.value
    return BuildGateReport(
        verdict, stages, library_path, summary_path, manifest_path, diagnostics
    )
