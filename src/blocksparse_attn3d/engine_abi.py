"""ctypes mirror of native/include/bsa/abi.h and host parity with the oracle.

Every output returned here was written by the compiled library.  Buffers start
as NaN and a nonzero status raises, so nothing can stand in for a native result.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np

from blocksparse_attn3d.build_gate import ARCH_TRAITS, MmaPath
from blocksparse_attn3d.masks import BlockCsrMask, MaskFamily, validate_block_csr
from blocksparse_attn3d.model_profiles import (
    MODEL_PROFILES, Grid, ModelId, NormKind, NormScope,
)
from blocksparse_attn3d.oracle import (
    OracleReport, OracleWorkload, Precision, make_oracle_workload, verify_blocksparse_oracle,
    workload_mask,
)
from blocksparse_attn3d.prologue import norm_param_shape
from blocksparse_attn3d.quant_reference import QuantMode

ABI_VERSION = 1
PARITY_GRIDS: tuple[Grid, ...] = ((8, 10, 16), (5, 9, 11))  # the second has partial blocks
PARITY_BLOCK: Grid = (2, 2, 4)
ParityCase = tuple[ModelId, Grid, MaskFamily]
PARITY_MODELS = (ModelId.WAN_2_1, ModelId.HUNYUAN_VIDEO_1_5)

NativeStatus = IntEnum(
    "NativeStatus",
    """
    OK NULL_POINTER ABI_VERSION_MISMATCH STRUCT_SIZE_MISMATCH BAD_GRID BAD_HEAD_LAYOUT
    BAD_ROPE_SPLIT BAD_ROPE_THETA BAD_NORM UNSUPPORTED_DTYPE SIZE_OVERFLOW BAD_BLOCK_COUNT
    BAD_TOKEN_OFFSETS INDPTR_BAD_START INDPTR_NOT_MONOTONE INDPTR_NNZ_MISMATCH EMPTY_ROW
    INDEX_OUT_OF_RANGE ROW_NOT_SORTED OUT_OF_MEMORY UNKNOWN_SELECTOR DEVICE_ERROR
    WARP_MMA_NOT_IMPLEMENTED WGMMA_NOT_IMPLEMENTED TCGEN05_NOT_IMPLEMENTED
    """,
    start=0,
)

_NORM_KINDS = {NormKind.RMS_NORM: 0, NormKind.LAYER_NORM: 1}
_NORM_SCOPES = {NormScope.PER_HEAD: 0, NormScope.ACROSS_HEADS: 1}
_QUANT_BITS = {QuantMode.INT8: 1, QuantMode.FP8: 2}
_Axes = ctypes.c_int64 * 3
_AFFINE = ("weight", "bias")
_POINTERS = (
    *("indptr", "indices", "block_token_offsets", "q", "k", "v"),
    *("q_weight", "q_bias", "k_weight", "k_bias", "out"),
)


class BsaRequest(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        *((name, _Axes) for name in ("grid", "block_shape", "rope_split")),
        *((name, ctypes.c_int64) for name in ("block_count", "nnz", "head_count", "head_dim")),
        ("rope_theta", ctypes.c_double),
        *((name, ctypes.c_int32) for name in ("norm_kind", "norm_scope", "dtype")),
        *((name, ctypes.c_void_p) for name in _POINTERS),
    ]


class BsaFieldLayout(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("offset", ctypes.c_uint64), ("size", ctypes.c_uint64)]


@dataclass(frozen=True)
class NativeCall:
    """A request together with the arrays its raw pointers refer to."""

    request: BsaRequest
    arrays: dict[str, np.ndarray]

    @property
    def out(self) -> np.ndarray:
        return self.arrays["out"]


def native_layout(library: ctypes.CDLL) -> list[tuple[str, int, int]]:
    count = ctypes.c_uint64()
    entries = library.bsa_request_layout(ctypes.byref(count))[: count.value]
    return [(entry.name.decode("ascii"), entry.offset, entry.size) for entry in entries]


def verify_library(library: ctypes.CDLL) -> None:
    """Raise ValueError unless version, struct layout and architecture table agree."""
    if library.bsa_abi_version() != ABI_VERSION:
        raise ValueError("library ABI version differs from the ctypes mirror")
    if library.bsa_request_size() != ctypes.sizeof(BsaRequest):
        raise ValueError("request size differs from the compiled ABI")
    fields = [(name, getattr(BsaRequest, name)) for name, *_ in BsaRequest._fields_]
    if native_layout(library) != [(name, field.offset, field.size) for name, field in fields]:
        raise ValueError("request field layout differs from the compiled ABI")
    paths = list(MmaPath)
    for arch, traits in ARCH_TRAITS.items():
        path, modes = ctypes.c_int32(), ctypes.c_int32()
        if library.bsa_arch_traits(traits.number, ctypes.byref(path), ctypes.byref(modes)) != 0:
            raise ValueError(f"{arch.value} is missing from the compiled traits")
        quant_bits = sum(_QUANT_BITS[mode] for mode in traits.quant_modes)
        if (path.value, modes.value) != (paths.index(traits.mma_path), quant_bits):
            raise ValueError(f"{arch.value} traits differ from the compiled traits")


def load_host_library(path: Path) -> ctypes.CDLL:
    library = ctypes.CDLL(str(path.resolve(strict=True)))
    request = ctypes.POINTER(BsaRequest)
    library.bsa_abi_version.restype = ctypes.c_uint32
    library.bsa_request_size.restype = ctypes.c_uint64
    library.bsa_request_layout.restype = ctypes.POINTER(BsaFieldLayout)
    library.bsa_host_attention.argtypes = [request]
    library.bsa_host_prologue.argtypes = [request, ctypes.c_void_p, ctypes.c_void_p]
    verify_library(library)
    return library


def _check_shapes(workload: OracleWorkload) -> None:
    """The engine cannot see buffer lengths, so they are checked before the call."""
    profile = workload.profile
    expected = (profile.head_count, int(np.prod(workload.grid)), profile.head_dim)
    if {x.shape for x in (workload.q, workload.k, workload.v)} != {expected}:
        raise ValueError("Q, K and V must be (heads, tokens, head_dim)")
    for norm in (workload.q_norm, workload.k_norm):
        if {norm.weight.shape, norm.bias.shape} != {norm_param_shape(profile)}:
            raise ValueError("norm parameter shape does not match the norm scope")


def make_native_call(workload: OracleWorkload, mask: BlockCsrMask) -> NativeCall:
    _check_shapes(workload)
    validate_block_csr(mask)
    if mask.grid != workload.grid:
        raise ValueError("mask grid differs from the workload grid")
    structure = [mask.indptr, mask.indices, np.cumsum([0, *mask.block_token_counts])]
    affine = [getattr(norm, x) for norm in (workload.q_norm, workload.k_norm) for x in _AFFINE]
    values = [workload.q, workload.k, workload.v, *affine, np.full_like(workload.v, np.nan)]
    buffers = [np.array(array, np.int64, order="C") for array in structure]
    buffers += [np.array(array, np.float32, order="C") for array in values]
    profile = workload.profile
    axes = [_Axes(*axis) for axis in (mask.grid, mask.block_shape, profile.rope_split)]
    counts = (mask.block_count, len(mask.indices), profile.head_count, profile.head_dim)
    norm = (_NORM_KINDS[profile.norm_kind], _NORM_SCOPES[profile.norm_scope])
    header = (ABI_VERSION, ctypes.sizeof(BsaRequest), *axes, *counts, profile.rope_theta)
    request = BsaRequest(*header, *norm, 0, *(array.ctypes.data for array in buffers))
    return NativeCall(request, dict(zip(_POINTERS, buffers, strict=True)))


def _raise_for_status(status: int) -> None:
    if status != NativeStatus.OK:
        raise ValueError(f"native engine returned {NativeStatus(status).name}")


def native_attention(
    library: ctypes.CDLL, workload: OracleWorkload, mask: BlockCsrMask
) -> np.ndarray:
    call = make_native_call(workload, mask)
    _raise_for_status(library.bsa_host_attention(call.request))
    return call.out


def native_prologue(
    library: ctypes.CDLL, workload: OracleWorkload, mask: BlockCsrMask
) -> tuple[np.ndarray, np.ndarray]:
    """Q and K after the fused prologue."""
    call = make_native_call(workload, mask)
    fused = call.out, np.full_like(call.out, np.nan)
    _raise_for_status(library.bsa_host_prologue(call.request, *(x.ctypes.data for x in fused)))
    return fused


def run_host_abi_parity(library_path: Path) -> dict[ParityCase, OracleReport]:
    """Compare native outputs with the dense oracle; exceeding its FP32 limits raises."""
    library = load_host_library(library_path)
    reports = {}
    for model in PARITY_MODELS:
        for grid in PARITY_GRIDS:
            for family in MaskFamily:
                workload = make_oracle_workload(
                    MODEL_PROFILES[model], family, grid, PARITY_BLOCK, head_count=2, seed=7
                )
                mask = workload_mask(workload)
                output = native_attention(library, workload, mask)
                report = verify_blocksparse_oracle(workload, mask, output, Precision.FP32)
                reports[model, grid, family] = report
    return reports
