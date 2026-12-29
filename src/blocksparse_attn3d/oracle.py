"""Exact dense masked SDPA oracle and the block-CSR evaluation judged against it.

The two paths share no mask expansion.  The dense oracle maps each token to its
block by coordinate division; the block-CSR path enumerates the tokens of each
block from its axis ranges.  The dense side also uses the unfused prologue, and
the block-CSR side the fused one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np

from blocksparse_attn3d.masks import (
    TARGET_DENSITY,
    BlockCsrMask,
    MaskFamily,
    SparsityReport,
    block_grid_shape,
    block_token_lists,
    build_block_csr_mask,
    validate_block_csr,
)
from blocksparse_attn3d.model_profiles import Grid, ModelProfile, validate_profile
from blocksparse_attn3d.prologue import (
    NormParams,
    fused_prologue,
    norm_param_shape,
    token_coordinates,
    unfused_prologue,
)

MAX_DENSE_TOKENS = 1280
V_AMPLITUDE_LIMIT = 0.25
MIN_COS_SIM = 0.999995
MIN_SIGNAL_TO_TOLERANCE = 10.0


class Precision(StrEnum):
    FP32 = "FP32"
    FP16 = "FP16"
    BF16 = "BF16"


L_INF_LIMITS: dict[Precision, float] = {
    Precision.FP32: 1e-6,
    Precision.FP16: 5e-4,
    Precision.BF16: 2e-3,
}


def round_to_fp16(x: np.ndarray) -> np.ndarray:
    """FP32 to binary16 (round-half-to-even), returned widened to FP32."""
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


def round_to_bf16(x: np.ndarray) -> np.ndarray:
    """FP32 to bfloat16 (round-half-to-even) on the bit pattern, widened to FP32."""
    source = np.asarray(x, dtype=np.float32)
    bits = source.view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    result = rounded.astype(np.uint32).view(np.float32)
    return np.where(np.isnan(source), np.float32(np.nan), result)


def _keep_fp32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


STORAGE_ROUNDING: dict[Precision, Callable[[np.ndarray], np.ndarray]] = {
    Precision.FP32: _keep_fp32,
    Precision.FP16: round_to_fp16,
    Precision.BF16: round_to_bf16,
}


@dataclass(frozen=True)
class OracleWorkload:
    """Raw (pre-norm) Q, K, V plus everything needed to rebuild the mask."""

    profile: ModelProfile
    family: MaskFamily
    grid: Grid
    block_shape: Grid
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    q_norm: NormParams
    k_norm: NormParams


@dataclass(frozen=True)
class OracleReport:
    """Evidence for an accepted output; a rejected output raises instead."""

    mask_digest: str
    precision: Precision
    l_inf: float
    l_inf_limit: float
    cos_sim: float
    v_amplitude: float
    reference_max_abs: float
    sparsity: SparsityReport


def make_oracle_workload(
    profile: ModelProfile,
    family: MaskFamily,
    grid: Grid,
    block_shape: Grid,
    head_count: int,
    seed: int,
) -> OracleWorkload:
    """Seeded inputs on a reduced grid, using ``head_count`` heads of the profile.

    K is correlated with Q so attention is peaked and outputs stay well above the
    tolerances; V is uniform within the amplitude limit.
    """
    reduced = replace(profile, head_count=head_count)
    rng = np.random.default_rng(seed)
    shape = (head_count, int(np.prod(grid)), profile.head_dim)
    q = rng.standard_normal(shape, dtype=np.float32)
    k = np.float32(0.5) * q + np.float32(0.866) * rng.standard_normal(shape, dtype=np.float32)
    v = rng.uniform(-V_AMPLITUDE_LIMIT, V_AMPLITUDE_LIMIT, shape).astype(np.float32)
    affine = norm_param_shape(reduced)
    q_norm, k_norm = (
        NormParams(
            weight=rng.uniform(0.9, 1.1, affine).astype(np.float32),
            bias=rng.uniform(-0.05, 0.05, affine).astype(np.float32),
        )
        for _ in range(2)
    )
    return OracleWorkload(reduced, family, grid, block_shape, q, k, v, q_norm, k_norm)


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Max-subtracted softmax over the last axis, in the dtype of ``logits``."""
    weights = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return weights / np.sum(weights, axis=-1, keepdims=True)


def expand_dense_mask(mask: BlockCsrMask) -> np.ndarray:
    """Token-level boolean mask from coordinate division (oracle side only)."""
    count = mask.block_count
    allowed = np.zeros((count, count), dtype=np.bool_)
    allowed[np.repeat(np.arange(count), np.diff(mask.indptr)), mask.indices] = True
    _, blocks_h, blocks_w = block_grid_shape(mask.grid, mask.block_shape)
    t, h, w = (token_coordinates(mask.grid) // np.array(mask.block_shape)).T
    owner = (t * blocks_h + h) * blocks_w + w
    return allowed[owner][:, owner]


def dense_masked_sdpa(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: BlockCsrMask
) -> np.ndarray:
    """Exact dense FP32 SDPA on post-prologue Q and K; reduced grids only."""
    if q.shape[1] > MAX_DENSE_TOKENS:
        raise ValueError(f"dense oracle is limited to {MAX_DENSE_TOKENS} tokens")
    if q.shape[1] != int(np.prod(mask.grid)):
        raise ValueError("token count does not match the mask grid")
    scale = np.float32(1.0 / np.sqrt(q.shape[-1]))
    logits = np.matmul(q, k.transpose(0, 2, 1)) * scale
    logits = np.where(expand_dense_mask(mask), logits, np.float32(-np.inf))
    return np.matmul(stable_softmax(logits), v)


def block_csr_sdpa(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: BlockCsrMask
) -> np.ndarray:
    """FP32 SDPA touching only the keys and values of blocks listed in the CSR."""
    if q.shape[1] != int(np.prod(mask.grid)):
        raise ValueError("token count does not match the mask grid")
    scale = np.float32(1.0 / np.sqrt(q.shape[-1]))
    tokens = block_token_lists(mask)
    out = np.empty_like(v)
    for row, queries in enumerate(tokens):
        columns = mask.indices[mask.indptr[row] : mask.indptr[row + 1]]
        keys = np.concatenate([tokens[column] for column in columns])
        logits = np.matmul(q[:, queries], k[:, keys].transpose(0, 2, 1)) * scale
        out[:, queries] = np.matmul(stable_softmax(logits), v[:, keys])
    return out


def workload_mask(workload: OracleWorkload) -> BlockCsrMask:
    """The canonical mask, rebuilt so that no caller-supplied mask is trusted."""
    return build_block_csr_mask(
        workload.family, workload.grid, workload.block_shape, TARGET_DENSITY
    )


def dense_reference_output(workload: OracleWorkload) -> np.ndarray:
    """Unfused prologue plus dense SDPA on the rebuilt mask."""
    coords = token_coordinates(workload.grid)
    q = unfused_prologue(workload.q, workload.q_norm, workload.profile, coords)
    k = unfused_prologue(workload.k, workload.k_norm, workload.profile, coords)
    return dense_masked_sdpa(q, k, workload.v, workload_mask(workload))


def evaluate_block_csr(
    workload: OracleWorkload, mask: BlockCsrMask, precision: Precision, coords: np.ndarray
) -> np.ndarray:
    """Fused prologue plus block-CSR SDPA with storage rounding at the boundary.

    Raw Q, K, V and the output are rounded to ``precision``; the arithmetic in
    between is FP32.  ``coords`` are the RoPE token positions.
    """
    rounding = STORAGE_ROUNDING[precision]
    q = fused_prologue(rounding(workload.q), workload.q_norm, workload.profile, coords)
    k = fused_prologue(rounding(workload.k), workload.k_norm, workload.profile, coords)
    return rounding(block_csr_sdpa(q, k, rounding(workload.v), mask))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y)))


def verify_blocksparse_oracle(
    workload: OracleWorkload, mask: BlockCsrMask, output: np.ndarray, precision: Precision
) -> OracleReport:
    """Judge ``output``, computed with ``mask``, against the dense FP32 oracle.

    Raises ValueError on any structural or numerical violation, so a rejection
    cannot be missed by not reading a flag.  Tolerances are not parameters.
    """
    validate_profile(workload.profile)
    sparsity = validate_block_csr(mask)
    if mask.density_target != TARGET_DENSITY:
        raise ValueError("oracle masks must use the 18/100 density target")
    if mask.digest != workload_mask(workload).digest:
        raise ValueError("mask digest differs from the workload mask")
    v_amplitude = float(np.max(np.abs(workload.v)))
    if not v_amplitude <= V_AMPLITUDE_LIMIT:
        raise ValueError("V amplitude exceeds the bound the tolerances assume")
    if output.shape != workload.v.shape:
        raise ValueError("output shape does not match V")
    if output.dtype != np.float32:
        raise ValueError("output must be widened to FP32")
    if not np.all(np.isfinite(output)):
        raise ValueError("output contains non-finite values")
    if not np.array_equal(STORAGE_ROUNDING[precision](output), output):
        raise ValueError("output is not representable in the declared storage type")

    reference = dense_reference_output(workload)
    limit = L_INF_LIMITS[precision]
    reference_max_abs = float(np.max(np.abs(reference)))
    if not reference_max_abs >= MIN_SIGNAL_TO_TOLERANCE * limit:
        raise ValueError("reference output is too small for the tolerance to be meaningful")
    l_inf = float(np.max(np.abs(output.astype(np.float64) - reference.astype(np.float64))))
    if not l_inf <= limit:
        raise ValueError(f"L_inf {l_inf:.3e} exceeds the {precision.value} limit {limit:.1e}")
    cos_sim = cosine_similarity(output, reference)
    if not cos_sim >= MIN_COS_SIM:
        raise ValueError(f"cos_sim {cos_sim:.8f} is below {MIN_COS_SIM}")
    return OracleReport(
        mask_digest=mask.digest,
        precision=precision,
        l_inf=l_inf,
        l_inf_limit=limit,
        cos_sim=cos_sim,
        v_amplitude=v_amplitude,
        reference_max_abs=reference_max_abs,
        sparsity=sparsity,
    )
