"""Plans, attests, loads and calls the v4 CUDA library; never runs a compiler."""

import ctypes
import hashlib
import os
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from blocksparse_attn3d.build_gate import NATIVE_ROOT, Command, optimization_flag
from blocksparse_attn3d.comparators import canonical_json_bytes

CUDA_SOURCE = "src/bsa3d_v4_cuda.cu"
V4_SOURCES = ("CMakeLists.txt", "include/bsa/v4_cuda_abi.h", CUDA_SOURCE)
BSA_V4_FLAG_PREVALIDATED_CSR = 1  # bit 0 of BsaV4Request.reserved


class CudaArchTarget(StrEnum):
    SM_86 = "86"
    SM_89 = "89"
    DUAL_SM86_SM89 = "86;89"


class CudaBuildBackend(StrEnum):
    CMAKE = "CMAKE"
    NVCC = "NVCC"


class CudaStatus(StrEnum):
    DEVICE_NOT_EXECUTED = "DEVICE_NOT_EXECUTED"
    DEVICE_READY = "DEVICE_READY"


@dataclass(frozen=True)
class CudaBuildPlan:
    commands: tuple[Command, ...]
    status: CudaStatus


@dataclass(frozen=True)
class V4Library:
    status: CudaStatus
    reason: str
    handle: ctypes.CDLL | None = None


def _fields(kind, names):
    return [(name, kind) for name in names.split()]


class BsaV4Request(ctypes.Structure):
    _fields_ = [
        *_fields(ctypes.c_void_p, "q k v out indptr indices workspace stream"),
        *_fields(ctypes.c_int64, "nnz workspace_bytes"),
        *_fields(ctypes.c_int32, "batch heads q_tokens kv_tokens head_dim mask_rows mode"),
        *_fields(ctypes.c_int32, "compute_capability is_bf16 min_ctas"),
        *_fields(ctypes.c_float, "scale"),
        *_fields(ctypes.c_int32, "reserved"),
    ]


def resolve_native_root(native_root=None) -> Path:
    """The path, else BSA3D_NATIVE_ROOT, else the repository's, else the bundled copy."""
    if explicit := native_root or os.environ.get("BSA3D_NATIVE_ROOT"):
        return Path(explicit)
    bundled = Path(__file__).resolve().parent / "_native"
    for root in (NATIVE_ROOT, bundled):
        if (root / "CMakeLists.txt").is_file():
            return root
    return NATIVE_ROOT


def build_v4_cuda_manifest(native_root=None) -> bytes:
    """Canonical JSON: each source's SHA-256 and a digest over all."""
    root = resolve_native_root(native_root)
    sources = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in V4_SOURCES}
    digest = hashlib.sha256(canonical_json_bytes(sources)).hexdigest()
    return canonical_json_bytes({"digest": digest, "sources": sources})


def plan_cuda_build(arch, opt_level=2, backend=CudaBuildBackend.CMAKE, build_dir=None):
    """Commands to run in the native root; output defaults to TMPDIR."""
    arch, backend = CudaArchTarget(arch), CudaBuildBackend(backend)
    out = Path(build_dir or f"{tempfile.gettempdir()}/bsa3d_v4_build").resolve()
    # A BSA3D_NATIVE_ROOT may be directly in TMPDIR, so its siblings are not source.
    roots = NATIVE_ROOT.parent, resolve_native_root().resolve()
    if any(out.is_relative_to(root) for root in roots):
        raise ValueError("build_dir is in the source tree")
    nvcc = ["nvcc", "-std=c++17", optimization_flag(opt_level), "-shared", "-Xcompiler", "-fPIC"]
    for number in arch.split(";"):
        nvcc += ["-gencode", f"arch=compute_{number},code=sm_{number}"]
    nvcc += ["-Iinclude", f"-DBSA_V4_TARGET_ARCH={arch.replace(';', '')}"]
    options = f"-DCMAKE_CUDA_ARCHITECTURES={arch}", f"-DBSA3D_OPT_LEVEL={opt_level}"
    out = str(out)
    commands = {
        CudaBuildBackend.CMAKE: (
            ("cmake", "-S", ".", "-B", out, *options),
            ("cmake", "--build", out),
        ),
        CudaBuildBackend.NVCC: (
            ("mkdir", "-p", out),
            (*nvcc, "-o", f"{out}/libbsa3d_v4.so", CUDA_SOURCE),
        ),
    }
    return CudaBuildPlan(commands[backend], CudaStatus.DEVICE_NOT_EXECUTED)


_REQUEST = ctypes.POINTER(BsaV4Request)
_SIGNATURES = {  # restype, *argtypes
    "bsa3d_v4_abi_version": (ctypes.c_int32,),
    "bsa3d_v4_request_size": (ctypes.c_int64,),
    "bsa3d_v4_b1_workspace_bytes": (ctypes.c_int64, _REQUEST),
    "bsa3d_v4_arch_capabilities": (ctypes.c_uint32, ctypes.c_int32),
    "bsa3d_v4_path_a_launch": (ctypes.c_int32, _REQUEST),
    "bsa3d_v4_path_b1_launch": (ctypes.c_int32, _REQUEST),
    "bsa3d_v4_pool_qk_launch": (ctypes.c_int32, _REQUEST, ctypes.c_void_p, ctypes.c_void_p),
}
_LIBRARY_CACHE: dict[Path, V4Library] = {}  # DEVICE_READY only


def clear_v4_cuda_library_cache() -> None:
    _LIBRARY_CACHE.clear()


def load_v4_cuda_library(library=None) -> V4Library:
    """Loads the given, BSA3D_V4_LIBRARY or bundled file, once per path that is ready."""
    bundled = Path(__file__).resolve().parent / "_native" / "libbsa3d_v4.so"
    try:
        path = Path(library or os.environ.get("BSA3D_V4_LIBRARY", bundled) or bundled).resolve()
        if path in _LIBRARY_CACHE:
            return _LIBRARY_CACHE[path]
        lib = ctypes.CDLL(str(path))
    except OSError as error:
        return V4Library(CudaStatus.DEVICE_NOT_EXECUTED, f"no library: {error!r}")
    for name, (restype, *argtypes) in _SIGNATURES.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = restype, argtypes
    abi = lib.bsa3d_v4_abi_version(), lib.bsa3d_v4_request_size()
    if abi != (4, ctypes.sizeof(BsaV4Request)):
        raise RuntimeError(f"wrong ABI: {abi}")
    if not lib.bsa3d_v4_arch_capabilities(0):
        return V4Library(CudaStatus.DEVICE_NOT_EXECUTED, "no supported device")
    return _LIBRARY_CACHE.setdefault(path, V4Library(CudaStatus.DEVICE_READY, "", lib))


def launch_pool_qk(lib, request, qp_ptr: int, kp_ptr: int) -> None:
    """Writes the block means of q and k; raises if the library refuses."""
    ref = ctypes.byref(request)
    status = lib.bsa3d_v4_pool_qk_launch(ref, ctypes.c_void_p(qp_ptr), ctypes.c_void_p(kp_ptr))
    if status:
        raise RuntimeError(f"BsaV4Status {status}")


def launch(lib, request, new_buffer) -> None:
    """Raises if the library refuses."""
    ref, launcher = ctypes.byref(request), lib.bsa3d_v4_path_a_launch
    if request.mode == 3:
        launcher = lib.bsa3d_v4_path_b1_launch
        request.workspace_bytes = lib.bsa3d_v4_b1_workspace_bytes(ref)
        buffer = new_buffer(request.workspace_bytes)
        request.workspace = buffer.data_ptr()
    if status := launcher(ref):
        raise RuntimeError(f"BsaV4Status {status}")
