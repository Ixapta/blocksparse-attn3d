"""Video DiT attention adapters."""

from copy import copy
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from math import prod
from numbers import Real

import numpy as np

from blocksparse_attn3d.masks import MaskFamily, build_block_csr_mask
from blocksparse_attn3d.oracle import stable_softmax
from blocksparse_attn3d.sdpa import (
    AttentionPrecision,
    ExecutionBackend,
    RoutingMode,
    block_sparse_sdpa,
)


class PatchScope(StrEnum):
    SELF_ATTENTION_ONLY = "SELF_ATTENTION_ONLY"
    ALL_ATTENTION = "ALL_ATTENTION"


class CrossAttentionPolicy(StrEnum):
    DENSE_PASSTHROUGH = "DENSE_PASSTHROUGH"
    REJECT_CROSS_ATTENTION = "REJECT_CROSS_ATTENTION"


class GridPolicy(StrEnum):
    EXPLICIT_3D_GRID = "EXPLICIT_3D_GRID"
    ONLINE_ROUTED_GRID = "ONLINE_ROUTED_GRID"


@dataclass(frozen=True)
class AttentionPatchConfig:
    mask_family: MaskFamily = MaskFamily.STA
    precision: AttentionPrecision = AttentionPrecision.EXACT_FP16
    routing: RoutingMode = RoutingMode.ONLINE_TILE_POOLED
    backend: ExecutionBackend = ExecutionBackend.AUTO
    sparsity_target: float = 0.8
    block_shape: tuple[int, int, int] = (1, 8, 8)
    grid: tuple[int, int, int] | None = None
    scope: PatchScope = PatchScope.SELF_ATTENTION_ONLY
    cross_attention_policy: CrossAttentionPolicy = CrossAttentionPolicy.DENSE_PASSTHROUGH

    @property
    def grid_policy(self) -> GridPolicy:
        if self.routing == RoutingMode.STATIC_CSR:
            return GridPolicy.EXPLICIT_3D_GRID
        return GridPolicy.ONLINE_ROUTED_GRID


def validate_patch_config(config: AttentionPatchConfig) -> None:
    MaskFamily(config.mask_family)
    precision = AttentionPrecision(config.precision)
    ExecutionBackend(config.backend)
    RoutingMode(config.routing)
    PatchScope(config.scope)
    CrossAttentionPolicy(config.cross_attention_policy)
    if precision is AttentionPrecision.FP8_QK_OPT_IN:
        raise ValueError("attention patching requires exact precision")
    target = config.sparsity_target
    if not (isinstance(target, Real) and not isinstance(target, bool)):
        raise ValueError("sparsity_target must be numeric")
    if not 0 <= target < 1:
        raise ValueError("sparsity_target must be in [0, 1)")
    for axes in (config.block_shape, config.grid):
        if axes is None:
            continue
        if not (isinstance(axes, tuple) and len(axes) == 3):
            raise ValueError("expected a 3D shape")
        if not all(type(axis) is int and axis > 0 for axis in axes):
            raise ValueError("axes must be positive integers")
    if prod(config.block_shape) != 64:
        raise ValueError("block_shape must contain 64 tokens")
    if config.grid_policy is GridPolicy.EXPLICIT_3D_GRID:
        grid = config.grid
        if grid is None:
            raise ValueError("static routing requires a grid")
        if any(n % b for n, b in zip(grid, config.block_shape)):
            raise ValueError("grid must divide into full blocks")


def split_heads(x, heads):
    batch, tokens, channels = x.shape
    return x.reshape(batch, tokens, heads, channels // heads).swapaxes(1, 2)


def merge_heads(x):
    batch, heads, tokens, width = x.shape
    return x.swapaxes(1, 2).reshape(batch, tokens, heads * width)


def _norm_expected_dim(norm):
    """The channel count a norm is built for, or None if it does not say."""
    weight_shape = getattr(getattr(norm, "weight", None), "shape", None)
    shape = getattr(norm, "normalized_shape", None)
    if isinstance(shape, (tuple, list)) and len(shape) != 1:
        raise ValueError("QK norms must normalize one axis")
    for size in (shape, weight_shape, getattr(norm, "dim", None)):
        if isinstance(size, (tuple, list)) and len(size) == 1:
            return int(size[0])
        if type(size) is int and size > 0:  # a negative dim is an axis, not a width
            return size
    return None


def _split_and_norm(x, norm, heads):
    """Splits heads; the norm runs across heads (Wan) or per head, as it was built."""
    if norm is None:
        return split_heads(x, heads)
    inner_dim, expected = x.shape[-1], _norm_expected_dim(norm)
    if heads > 1 and expected == inner_dim:
        return split_heads(norm(x), heads)
    if expected not in (None, inner_dim // heads):
        raise ValueError(f"QK norm width {expected} fits neither {inner_dim} nor {heads} heads of it")
    return norm(split_heads(x, heads))


def _is_complex(x):
    return "complex" in str(getattr(x, "dtype", ""))


def _rope_part(part, like):
    """An FP32 cos or sin that broadcasts to (B, H, N, D or D // 2)."""
    (batch, heads, tokens, width), shape = like.shape, tuple(part.shape)
    if len(shape) == 2:
        part = part[None, None]
    elif len(shape) == 3:
        part = part[:, None]
    elif len(shape) == 4 and shape[1:3] == (tokens, 1):
        part = part.swapaxes(1, 2)
    fits = len(part.shape) == 4 and width % 2 == 0
    if not (fits and part.shape[0] in (1, batch) and part.shape[1] in (1, heads)
            and part.shape[2] == tokens and part.shape[3] in (width, width // 2)):
        raise ValueError(f"rotary_emb shape {shape} does not fit {tuple(like.shape)}")
    if isinstance(part, np.ndarray):
        return part.astype(np.float32)
    return part.to(like.device).float()


def _rotate_pairs(x, cos, sin):
    (cos_even, cos_odd), (sin_even, sin_odd) = (
        (p[..., 0::2], p[..., 1::2]) if p.shape[-1] == x.shape[-1] else (p, p)
        for p in (_rope_part(cos, x), _rope_part(sin, x))
    )
    numpy = isinstance(x, np.ndarray)
    y = x.astype(np.float32) if numpy else x.float()
    out = np.empty_like(y) if numpy else y.new_empty(y.shape)
    even, odd = y[..., 0::2], y[..., 1::2]
    out[..., 0::2] = even * cos_even - odd * sin_even
    out[..., 1::2] = odd * cos_odd + even * sin_odd
    return out.astype(x.dtype) if numpy else out.to(x.dtype)


def apply_rotary_emb_to_qk(q, k, rotary_emb):
    """Rotates channel pairs (2i, 2i + 1) of (B, H, N, D) q and k in FP32.

    rotary_emb is (cos, sin), D or D // 2 wide, or a complex array, D // 2 wide.
    Its axes are (N, D*), (B, N, D*), (B, N, 1, D*), (B, 1, N, D*) or (B, H, N, D*).
    """
    parts, widths = rotary_emb, [q.shape[-1], q.shape[-1] // 2]
    if _is_complex(parts):
        parts, widths = (parts.real, parts.imag), widths[1:]
    pair = isinstance(parts, (tuple, list)) and len(parts) == 2
    if not pair or any(map(_is_complex, parts)):
        raise ValueError("rotary_emb must be a real (cos, sin) or one complex array")
    shapes = [tuple(getattr(x, "shape", ())) for x in parts]
    if shapes[0] != shapes[1] or not shapes[0] or shapes[0][-1] not in widths:
        raise ValueError(f"bad rotary_emb shapes: {shapes}")
    return _rotate_pairs(q, *parts), _rotate_pairs(k, *parts)


class IxiBlockSparse3DAttnProcessor:
    """Static attention expects tile-major token order."""

    def __init__(self, config=None):
        self.config = AttentionPatchConfig() if config is None else config
        validate_patch_config(self.config)
        self.mask = None
        if self.config.grid_policy is GridPolicy.EXPLICIT_3D_GRID:
            cfg = self.config
            density = 1 - Fraction(str(cfg.sparsity_target))
            self.mask = build_block_csr_mask(cfg.mask_family, cfg.grid, cfg.block_shape, density)

    def attend(self, q, k, v, *, scale=None):
        cfg = self.config
        if cfg.grid is not None and q.shape[-2] != prod(cfg.grid):
            raise ValueError("self-attention token count does not match the 3D grid")
        csr = {} if self.mask is None else dict(indptr=self.mask.indptr, indices=self.mask.indices)
        return block_sparse_sdpa(
            q, k, v, **csr, precision=cfg.precision, backend=cfg.backend,
            routing=cfg.routing, sparsity_target=cfg.sparsity_target, scale=scale,
        )

    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
        temb=None, rotary_emb=None, **kwargs,
    ):
        if attention_mask is not None:
            raise ValueError("attention_mask is unsupported")
        cross = encoder_hidden_states is not None
        if cross and self.config.cross_attention_policy == CrossAttentionPolicy.REJECT_CROSS_ATTENTION:
            raise ValueError("cross-attention is disabled by the patch policy")
        source = encoder_hidden_states if cross else hidden_states
        heads = getattr(attn, "heads", getattr(attn, "num_heads", None))
        q = _split_and_norm(attn.to_q(hidden_states), getattr(attn, "norm_q", None), heads)
        k = _split_and_norm(attn.to_k(source), getattr(attn, "norm_k", None), heads)
        v = split_heads(attn.to_v(source), heads)
        if rotary_emb is not None and not cross:
            q, k = apply_rotary_emb_to_qk(q, k, rotary_emb)
        scale = getattr(attn, "scale", None)
        if cross:
            scale = q.shape[-1] ** -0.5 if scale is None else scale
            if isinstance(q, np.ndarray):
                scores = q.astype(np.float32) @ k.astype(np.float32).swapaxes(-1, -2)
                result = (stable_softmax(scores * scale) @ v).astype(q.dtype)
            else:
                scores = q.float() @ k.float().swapaxes(-1, -2)
                result = ((scores * scale).softmax(dim=-1) @ v.float()).to(q.dtype)
        else:
            result = self.attend(q, k, v, scale=scale)
        output = merge_heads(result)
        if callable(attn.to_out) and not hasattr(attn.to_out, "__iter__"):
            return attn.to_out(output)
        for layer in attn.to_out:
            output = layer(output)
        return output


@dataclass(frozen=True)
class PatchReport:
    model: object
    entries: tuple[tuple[object, str, object], ...]


def patch_video_dit_attention(model, config=None) -> PatchReport:
    processor = IxiBlockSparse3DAttnProcessor(config)
    entries = []
    seen = set()
    modules = model.named_modules() if hasattr(model, "named_modules") else [("", model)]
    mapped = {}
    for name, module in modules:
        if id(module) in seen:
            continue
        if not all(hasattr(module, attr) for attr in ("to_q", "to_k", "to_v", "to_out")):
            continue
        if processor.config.scope == PatchScope.SELF_ATTENTION_ONLY:
            if getattr(module, "is_cross_attention", getattr(module, "cross_attention_dim", None)):
                continue
        setter = getattr(module, "set_processor", None)
        key = ""
        if callable(setter):
            current = module.processor
        else:
            key = f"{name}.processor" if name else "processor"
            if key not in getattr(model, "attn_processors", {}):
                continue
            current = model.attn_processors[key]
        original = current
        if isinstance(current, IxiBlockSparse3DAttnProcessor):
            original = getattr(current, "_original", current)
        replacement = copy(processor)
        replacement._original = original
        if key:
            mapped[key] = replacement
        else:
            setter(replacement)
        seen.add(id(module))
        entries.append((module, key, original))
    if mapped:
        model.set_attn_processor(dict(model.attn_processors) | mapped)
    return PatchReport(model, tuple(entries))


def unpatch_video_dit_attention(model, report: PatchReport) -> int:
    if report.model is not model:
        raise ValueError("patch report belongs to another model")
    restored = {}
    for module, key, original in report.entries:
        if key:
            restored[key] = original
        else:
            module.set_processor(original)
    if restored:
        model.set_attn_processor(dict(model.attn_processors) | restored)
    return len(report.entries)
