"""Video DiT attention profiles: token grids, heads, 3D-RoPE splits and QK norms.

Provenance is tracked per field.  ``SPECIFIED`` marks a value confirmed against
the package specification.  ``UNCONFIRMED`` marks a value that was not checked
against a published config; it is a working assumption, never a fact.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

Grid = tuple[int, int, int]


class ModelId(StrEnum):
    WAN_2_1 = "WAN_2_1"
    WAN_2_2 = "WAN_2_2"
    HUNYUAN_VIDEO_1_5 = "HUNYUAN_VIDEO_1_5"
    LTX_2 = "LTX_2"
    LTX_2_5 = "LTX_2_5"
    COGVIDEOX = "COGVIDEOX"


class NormKind(StrEnum):
    RMS_NORM = "RMS_NORM"
    LAYER_NORM = "LAYER_NORM"


class NormScope(StrEnum):
    PER_HEAD = "PER_HEAD"
    ACROSS_HEADS = "ACROSS_HEADS"


class Source(StrEnum):
    SPECIFIED = "SPECIFIED"
    UNCONFIRMED = "UNCONFIRMED"


class ProfileField(StrEnum):
    """Profile attributes that carry a source; values are attribute names."""

    TOKEN_GRIDS = "token_grids"
    HEAD_COUNT = "head_count"
    HEAD_DIM = "head_dim"
    ROPE_SPLIT = "rope_split"
    ROPE_THETA = "rope_theta"
    NORM_KIND = "norm_kind"
    NORM_SCOPE = "norm_scope"


@dataclass(frozen=True)
class ModelProfile:
    """One model's attention geometry; ``token_grids`` are post-patchify (T, H, W)."""

    model: ModelId
    token_grids: tuple[Grid, ...]
    head_count: int
    head_dim: int
    rope_split: Grid
    rope_theta: float
    norm_kind: NormKind
    norm_scope: NormScope
    confirmed_fields: frozenset[ProfileField]
    note: str

    def source_of(self, field: ProfileField) -> Source:
        return (Source.UNCONFIRMED, Source.SPECIFIED)[field in self.confirmed_fields]

    @property
    def provenance(self) -> str:
        """Every field with its source, followed by the free-text note."""
        fields = "; ".join(f"{field.value}={self.source_of(field).value}" for field in ProfileField)
        return f"{fields} | {self.note}"


def validate_profile(profile: ModelProfile) -> None:
    """Raise ValueError unless the profile is internally consistent."""
    if not profile.token_grids:
        raise ValueError("profile declares no token grid")
    if min(min(grid) for grid in profile.token_grids) < 1:
        raise ValueError("token grid axes must be positive")
    if profile.head_count < 1:
        raise ValueError("head_count must be positive")
    if len(profile.rope_split) != 3:
        raise ValueError("rope_split must have one entry per axis (T, H, W)")
    if min(profile.rope_split) < 2:
        raise ValueError("every RoPE axis needs at least one rotation pair")
    if any(size % 2 for size in profile.rope_split):
        raise ValueError("RoPE axis sizes must be even")
    if sum(profile.rope_split) != profile.head_dim:
        raise ValueError("RoPE split must sum to the head dimension")


_F = ProfileField

MODEL_PROFILES: dict[ModelId, ModelProfile] = {
    profile.model: profile
    for profile in (
        ModelProfile(
            model=ModelId.WAN_2_1,
            token_grids=((21, 30, 52), (21, 45, 80)),
            head_count=40,
            head_dim=128,
            rope_split=(44, 42, 42),
            rope_theta=10000.0,
            norm_kind=NormKind.RMS_NORM,
            norm_scope=NormScope.ACROSS_HEADS,
            confirmed_fields=frozenset(
                {_F.TOKEN_GRIDS, _F.HEAD_DIM, _F.ROPE_SPLIT, _F.NORM_KIND, _F.NORM_SCOPE}
            ),
            note="480p and 720p grids; RMSNorm is applied before the head split; "
            "head count assumes the 14B variant",
        ),
        ModelProfile(
            model=ModelId.HUNYUAN_VIDEO_1_5,
            token_grids=((31, 45, 80),),
            head_count=16,
            head_dim=128,
            rope_split=(16, 56, 56),
            rope_theta=256.0,
            norm_kind=NormKind.RMS_NORM,
            norm_scope=NormScope.PER_HEAD,
            confirmed_fields=frozenset({_F.TOKEN_GRIDS, _F.HEAD_DIM, _F.ROPE_SPLIT}),
            note="720p with 121 frames; head dimension follows from the split sum",
        ),
        ModelProfile(
            model=ModelId.LTX_2,
            token_grids=((16, 16, 24),),
            head_count=32,
            head_dim=128,
            rope_split=(44, 42, 42),
            rope_theta=10000.0,
            norm_kind=NormKind.RMS_NORM,
            norm_scope=NormScope.ACROSS_HEADS,
            confirmed_fields=frozenset(),
            note="placeholder geometry; the upstream RoPE may not reduce to a "
            "contiguous per-axis head split, so check it before any parity claim",
        ),
        ModelProfile(
            model=ModelId.COGVIDEOX,
            token_grids=((13, 30, 45),),
            head_count=48,
            head_dim=64,
            rope_split=(16, 24, 24),
            rope_theta=10000.0,
            norm_kind=NormKind.LAYER_NORM,
            norm_scope=NormScope.PER_HEAD,
            confirmed_fields=frozenset(
                {_F.TOKEN_GRIDS, _F.HEAD_DIM, _F.ROPE_SPLIT, _F.NORM_KIND}
            ),
            note="480x720 with 49 frames; QK norm is LayerNorm, not RMSNorm; "
            "head count assumes the 5B variant",
        ),
    )
}
MODEL_PROFILES[ModelId.WAN_2_2] = replace(
    MODEL_PROFILES[ModelId.WAN_2_1],
    model=ModelId.WAN_2_2,
    confirmed_fields=frozenset(),
    note="assumed to share the Wan 2.1 14B attention geometry; the 5B variant is not modelled",
)
MODEL_PROFILES[ModelId.LTX_2_5] = replace(
    MODEL_PROFILES[ModelId.LTX_2],
    model=ModelId.LTX_2_5,
    note="placeholder copied from the LTX-2 entry; no config was consulted",
)
