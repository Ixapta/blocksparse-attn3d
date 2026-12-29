"""Exact specification of the INT8 and FP8 quantized attention modes.

Both modes quantize post-prologue Q and K to INT8 with one symmetric scale per
(head, block), accumulate logits in INT32 and take the softmax in FP32.

* INT8: P is UINT8 with scale 1/255, V is INT8 with scale max|V_block| / 127,
  and P*V accumulates in INT32.
* FP8: P is E4M3 with scale 1/448, V is E4M3 with scale max|V_block| / 448,
  and P*V accumulates in FP32.

All rounding is half-to-even.  A quantized kernel is judged against this
specification.  Its distance from FP32 is information, not a pass criterion.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from blocksparse_attn3d.masks import BlockCsrMask, block_token_lists
from blocksparse_attn3d.oracle import cosine_similarity, stable_softmax

INT8_LIMIT = 127
UINT8_LIMIT = 255
E4M3_MAX = 448.0
_E4M3_MIN_EXPONENT = -6
_E4M3_MANTISSA_BITS = 3


class QuantMode(StrEnum):
    INT8 = "INT8"
    FP8 = "FP8"


class ErrorRole(StrEnum):
    INFORMATION_ONLY = "INFORMATION_ONLY"


def symmetric_scale(x: np.ndarray, code_max: float) -> np.ndarray:
    """FP32 max|x| / code_max over the last two axes; an all-zero block gets 1."""
    peak = np.max(np.abs(x), axis=(-2, -1), keepdims=True).astype(np.float32)
    return np.where(peak > 0, peak / np.float32(code_max), np.float32(1))


def quantize_int8(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """clamp(round_half_even(x / scale), -127, 127); -128 is never produced."""
    return np.clip(np.rint(x / scale), -INT8_LIMIT, INT8_LIMIT).astype(np.int8)


def quantize_uint8_probability(p: np.ndarray) -> np.ndarray:
    """clamp(round_half_even(p * 255), 0, 255)."""
    scaled = np.rint(np.asarray(p, dtype=np.float32) * np.float32(UINT8_LIMIT))
    return np.clip(scaled, 0, UINT8_LIMIT).astype(np.uint8)


def _e4m3_exponent(magnitude: np.ndarray) -> np.ndarray:
    """floor(log2(magnitude)), floored at the subnormal exponent; zero maps there."""
    exponent = np.frexp(magnitude)[1] - 1
    return np.where(magnitude > 0, np.maximum(exponent, _E4M3_MIN_EXPONENT), _E4M3_MIN_EXPONENT)


def round_to_e4m3(x: np.ndarray) -> np.ndarray:
    """Nearest E4M3 value (half-to-even), saturating at +-448, as FP32."""
    source = np.asarray(x, dtype=np.float32)
    if np.any(np.isnan(source)):
        raise ValueError("E4M3 reference does not accept NaN")
    bounded = np.clip(source, -E4M3_MAX, E4M3_MAX).astype(np.float64)
    quantum = np.ldexp(1.0, _e4m3_exponent(np.abs(bounded)) - _E4M3_MANTISSA_BITS)
    return (np.rint(bounded / quantum) * quantum).astype(np.float32)


def encode_e4m3(x: np.ndarray) -> np.ndarray:
    """E4M3 bit patterns: sign, 4 exponent bits (bias 7), 3 mantissa bits."""
    value = round_to_e4m3(x).astype(np.float64)
    magnitude = np.abs(value)
    exponent = _e4m3_exponent(magnitude)
    # In units of the quantum a normal value is 8..15 and a subnormal 0..7, so
    # adding (biased exponent - 1) << 3 yields the packed field in both cases.
    units = np.ldexp(magnitude, _E4M3_MANTISSA_BITS - exponent).astype(np.int64)
    packed = ((exponent - _E4M3_MIN_EXPONENT) << _E4M3_MANTISSA_BITS) + units
    return (packed | (np.signbit(value).astype(np.int64) << 7)).astype(np.uint8)


def _aggregate_int8(p: np.ndarray, v: np.ndarray, v_scale: np.ndarray) -> np.ndarray:
    codes = np.matmul(
        quantize_uint8_probability(p).astype(np.int32), quantize_int8(v, v_scale).astype(np.int32)
    )
    return codes.astype(np.float32) * (v_scale / np.float32(UINT8_LIMIT))


def _aggregate_fp8(p: np.ndarray, v: np.ndarray, v_scale: np.ndarray) -> np.ndarray:
    peak = np.float32(E4M3_MAX)
    total = np.matmul(round_to_e4m3(p * peak), round_to_e4m3(v / v_scale))
    return total * (v_scale / peak)


@dataclass(frozen=True)
class QuantSpec:
    """How a mode stores V and multiplies P by V for one block pair."""

    v_code_max: float
    aggregate: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


QUANT_SPECS: dict[QuantMode, QuantSpec] = {
    QuantMode.INT8: QuantSpec(v_code_max=INT8_LIMIT, aggregate=_aggregate_int8),
    QuantMode.FP8: QuantSpec(v_code_max=E4M3_MAX, aggregate=_aggregate_fp8),
}


@dataclass(frozen=True)
class QuantErrorReport:
    """Distance from FP32; carries no limit because none applies."""

    mode: QuantMode
    role: ErrorRole
    mask_digest: str
    l_inf: float
    cos_sim: float


def int8_logits(
    q: np.ndarray, k: np.ndarray, q_scale: np.ndarray, k_scale: np.ndarray
) -> np.ndarray:
    """FP32 logits of one block pair from an INT32 dot product of INT8 codes."""
    q_codes = quantize_int8(q, q_scale).astype(np.int32)
    k_codes = quantize_int8(k, k_scale).astype(np.int32)
    accumulated = np.matmul(q_codes, k_codes.swapaxes(-1, -2))
    factor = q_scale * k_scale * np.float32(1.0 / np.sqrt(q.shape[-1]))
    return accumulated.astype(np.float32) * factor


def quantized_block_csr_sdpa(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: BlockCsrMask, mode: QuantMode
) -> np.ndarray:
    """Reference output of a quantized mode on post-prologue FP32 Q and K."""
    if q.shape[1] != int(np.prod(mask.grid)):
        raise ValueError("token count does not match the mask grid")
    spec = QUANT_SPECS[mode]
    tokens = block_token_lists(mask)
    q_scales = [symmetric_scale(q[:, ids], INT8_LIMIT) for ids in tokens]
    k_scales = [symmetric_scale(k[:, ids], INT8_LIMIT) for ids in tokens]
    v_scales = [symmetric_scale(v[:, ids], spec.v_code_max) for ids in tokens]
    out = np.zeros_like(v)
    for row, queries in enumerate(tokens):
        columns = mask.indices[mask.indptr[row] : mask.indptr[row + 1]]
        logits = [
            int8_logits(q[:, queries], k[:, tokens[c]], q_scales[row], k_scales[c])
            for c in columns
        ]
        probabilities = stable_softmax(np.concatenate(logits, axis=-1))
        edges = np.cumsum([len(tokens[c]) for c in columns])[:-1]
        for column, p in zip(columns, np.split(probabilities, edges, axis=-1), strict=True):
            out[:, queries] += spec.aggregate(p, v[:, tokens[column]], v_scales[column])
    return out


def report_quant_error(
    mode: QuantMode, output: np.ndarray, fp32_output: np.ndarray, mask: BlockCsrMask
) -> QuantErrorReport:
    """Describe the distance from FP32 without judging it."""
    return QuantErrorReport(
        mode=mode,
        role=ErrorRole.INFORMATION_ONLY,
        mask_digest=mask.digest,
        l_inf=float(np.max(np.abs(output.astype(np.float64) - fp32_output.astype(np.float64)))),
        cos_sim=cosine_similarity(output, fp32_output),
    )
