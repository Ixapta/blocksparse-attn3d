"""FP32 reference for QK normalization followed by 3D rotary embedding.

Arrays are shaped (heads, tokens, head_dim).  RoPE rotates interleaved pairs
(x[2i], x[2i+1]); the head dimension is partitioned contiguously into T, H and W
sections.  Angles are formed in FP64, and their cosine and sine rounded to FP32.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from blocksparse_attn3d.model_profiles import Grid, ModelProfile, NormKind, NormScope

NORM_EPS = np.float32(1e-6)

_SCOPE_AXES: dict[NormScope, tuple[int, ...]] = {
    NormScope.PER_HEAD: (2,),
    NormScope.ACROSS_HEADS: (0, 2),
}


@dataclass(frozen=True)
class NormParams:
    """Affine parameters, broadcastable to (heads, tokens, head_dim).

    PER_HEAD norms share one (1, 1, head_dim) vector; ACROSS_HEADS norms hold one
    entry per channel of the unsplit projection, shaped (heads, 1, head_dim).
    The bias applies to LAYER_NORM only.
    """

    weight: np.ndarray
    bias: np.ndarray


def norm_param_shape(profile: ModelProfile) -> tuple[int, int, int]:
    heads = {NormScope.PER_HEAD: 1, NormScope.ACROSS_HEADS: profile.head_count}
    return heads[profile.norm_scope], 1, profile.head_dim


def token_coordinates(grid: Grid) -> np.ndarray:
    """(tokens, 3) integer (t, h, w) positions in row-major token order."""
    return np.indices(grid).reshape(3, -1).T


def rope_tables(profile: ModelProfile, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FP32 cosine and sine tables shaped (tokens, head_dim / 2)."""
    angles = np.concatenate(
        [
            coords[:, axis, None]
            * profile.rope_theta ** (-np.arange(0, size, 2, dtype=np.float64) / size)
            for axis, size in enumerate(profile.rope_split)
        ],
        axis=1,
    )
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _check_inputs(
    x: np.ndarray, params: NormParams, profile: ModelProfile, coords: np.ndarray
) -> None:
    if x.dtype != np.float32:
        raise ValueError("prologue input must be FP32")
    if x.shape != (profile.head_count, len(coords), profile.head_dim):
        raise ValueError("prologue input must be (heads, tokens, head_dim)")
    for affine in (params.weight, params.bias):
        if affine.shape != norm_param_shape(profile):
            raise ValueError("norm parameter shape does not match the norm scope")


def _rms_norm(x: np.ndarray, params: NormParams, axes: tuple[int, ...]) -> np.ndarray:
    mean_square = np.mean(x * x, axis=axes, keepdims=True)
    return x / np.sqrt(mean_square + NORM_EPS) * params.weight


def _layer_norm(x: np.ndarray, params: NormParams, axes: tuple[int, ...]) -> np.ndarray:
    centered = x - np.mean(x, axis=axes, keepdims=True)
    variance = np.mean(centered * centered, axis=axes, keepdims=True)
    return centered / np.sqrt(variance + NORM_EPS) * params.weight + params.bias


_NORMS: dict[NormKind, Callable[[np.ndarray, NormParams, tuple[int, ...]], np.ndarray]] = {
    NormKind.RMS_NORM: _rms_norm,
    NormKind.LAYER_NORM: _layer_norm,
}


def normalize(x: np.ndarray, params: NormParams, profile: ModelProfile) -> np.ndarray:
    """QK normalization with the kind and scope the profile declares."""
    return _NORMS[profile.norm_kind](x, params, _SCOPE_AXES[profile.norm_scope])


def apply_rope(x: np.ndarray, profile: ModelProfile, coords: np.ndarray) -> np.ndarray:
    """Rotate each interleaved pair by its axis position times its frequency."""
    cos, sin = rope_tables(profile, coords)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * cos - x[..., 1::2] * sin
    out[..., 1::2] = x[..., 0::2] * sin + x[..., 1::2] * cos
    return out


def unfused_prologue(
    x: np.ndarray, params: NormParams, profile: ModelProfile, coords: np.ndarray
) -> np.ndarray:
    """Two-step reference: normalization, then RoPE."""
    _check_inputs(x, params, profile, coords)
    return apply_rope(normalize(x, params, profile), profile, coords)


# RMS_NORM is the uncentered, bias-free case of the fused form.
_CENTERING = {NormKind.RMS_NORM: np.float32(0), NormKind.LAYER_NORM: np.float32(1)}


def fused_prologue(
    x: np.ndarray, params: NormParams, profile: ModelProfile, coords: np.ndarray
) -> np.ndarray:
    """Single-pass form: the norm gain is folded into the rotation coefficients.

    out = inv * R(w * (x - shift)) + R(bias), so no normalized intermediate exists.
    """
    _check_inputs(x, params, profile, coords)
    axes = _SCOPE_AXES[profile.norm_scope]
    centering = _CENTERING[profile.norm_kind]
    shift = centering * np.mean(x, axis=axes, keepdims=True)
    bias = centering * params.bias
    cos, sin = rope_tables(profile, coords)
    even, odd = x[..., 0::2] - shift, x[..., 1::2] - shift
    w_even, w_odd = params.weight[..., 0::2], params.weight[..., 1::2]
    b_even, b_odd = bias[..., 0::2], bias[..., 1::2]
    energy = np.sum(even * even + odd * odd, axis=axes, keepdims=True)
    channels = np.float32(np.prod([x.shape[axis] for axis in axes]))
    inverse = np.float32(1) / np.sqrt(energy / channels + NORM_EPS)
    out = np.empty_like(x)
    out[..., 0::2] = inverse * (even * (w_even * cos) - odd * (w_odd * sin)) + (
        b_even * cos - b_odd * sin
    )
    out[..., 1::2] = inverse * (even * (w_even * sin) + odd * (w_odd * cos)) + (
        b_even * sin + b_odd * cos
    )
    return out
