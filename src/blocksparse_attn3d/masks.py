"""Deterministic 3D block-sparse masks in canonical block-CSR form.

Tokens are numbered row-major over (T, H, W); blocks row-major over the block
grid.  Every family is an integer block-pair score (lower is better).  Ties are
broken by the cyclic offset ``(col - row) mod N`` and then by row, which spreads
equal scores over rows.  No floating-point value decides mask membership.

SSTA and VSA select blocks from activations in real models.  Here the selection
is a data-independent surrogate so that masks are reproducible; it fixes the
sparsity structure and says nothing about model quality.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction

import numpy as np

from blocksparse_attn3d.model_profiles import Grid

TARGET_DENSITY = Fraction(18, 100)
PRODUCTION_BLOCK_SHAPE: Grid = (3, 5, 8)

_SSTA_STRIDE = 8
_SSTA_REACH = 4
_VSA_CUBE = 2
_VSA_PRIMES = np.array([3, 5, 7, 11, 13, 19, 23, 29], dtype=np.int64)


class MaskFamily(StrEnum):
    STA = "STA"
    SSTA = "SSTA"
    RADIAL = "RADIAL"
    VSA = "VSA"


class SparsityMode(StrEnum):
    EXACT = "EXACT"
    NEAREST_INTEGER = "NEAREST_INTEGER"


@dataclass(frozen=True)
class BlockCsrMask:
    family: MaskFamily
    grid: Grid
    block_shape: Grid
    density_target: Fraction
    indptr: np.ndarray
    indices: np.ndarray
    block_token_counts: np.ndarray
    digest: str

    @property
    def block_count(self) -> int:
        return len(self.block_token_counts)


@dataclass(frozen=True)
class SparsityReport:
    """Densities recounted from CSR arrays; ``nnz_deviation`` is nnz minus the ideal."""

    mode: SparsityMode
    block_count: int
    nnz: int
    nnz_deviation: Fraction
    block_density: Fraction
    token_density: Fraction


def block_grid_shape(grid: Grid, block_shape: Grid) -> Grid:
    """Blocks per axis, counting a partial boundary block as one block."""
    t, h, w = (-(-size // step) for size, step in zip(grid, block_shape, strict=True))
    return t, h, w


def nearest_nnz(block_count: int, density: Fraction) -> int:
    """Nearest integer to density * N * N; an exact half rounds up."""
    ideal = density * block_count * block_count
    return (2 * ideal.numerator + ideal.denominator) // (2 * ideal.denominator)


def _axis_sizes(size: int, step: int) -> np.ndarray:
    return np.array([min(step, size - start) for start in range(0, size, step)], dtype=np.int64)


def _token_counts(grid: Grid, block_shape: Grid) -> np.ndarray:
    t, h, w = (_axis_sizes(s, b) for s, b in zip(grid, block_shape, strict=True))
    return np.einsum("i,j,k->ijk", t, h, w).ravel()


def _block_coords(blocks: Grid) -> np.ndarray:
    return np.indices(blocks, dtype=np.int64).reshape(3, -1)


def _abs_deltas(blocks: Grid) -> np.ndarray:
    coords = _block_coords(blocks)
    return np.abs(coords[:, :, None] - coords[:, None, :])


def _score_sta(blocks: Grid) -> np.ndarray:
    """Sliding tile window: Chebyshev distance with each axis scaled to its extent."""
    bt, bh, bw = blocks
    dt, dh, dw = _abs_deltas(blocks)
    scaled = np.stack([dt * bh * bw, dh * bt * bw, dw * bt * bh])
    return scaled.max(axis=0) * (3 * bt * bh * bw) + scaled.sum(axis=0)


def _score_ssta(blocks: Grid) -> np.ndarray:
    """The STA window, plus a lattice of key blocks reachable at a wider radius."""
    t, h, w = _block_coords(blocks)
    selected = (3 * t + 5 * h + w) % _SSTA_STRIDE == 0
    window = _score_sta(blocks)
    return np.where(selected[None, :], window // _SSTA_REACH, window)


def _score_radial(blocks: Grid) -> np.ndarray:
    """Spatial window that halves each time the temporal distance doubles."""
    bt, bh, bw = blocks
    dt, dh, dw = _abs_deltas(blocks)
    octave = np.array([max(d, 1).bit_length() - 1 for d in range(bt)], dtype=np.int64)
    spatial = np.maximum(dh * bw, dw * bh) + max(bh, bw)
    return (spatial << octave[dt]) * bt + dt


def _score_vsa(blocks: Grid) -> np.ndarray:
    """Coarse stage: cubes of blocks are ranked by an integer feature affinity."""
    cubes = block_grid_shape(blocks, (_VSA_CUBE,) * 3)
    cube_of = np.ravel_multi_index(tuple(_block_coords(blocks) // _VSA_CUBE), cubes)
    features = (np.arange(1, np.prod(cubes) + 1)[:, None] * _VSA_PRIMES) % 17 - 8
    affinity = features @ features.T
    score = affinity.max() + 1 - affinity
    np.fill_diagonal(score, 0)
    return score[np.ix_(cube_of, cube_of)]


_SCORES: dict[MaskFamily, Callable[[Grid], np.ndarray]] = {
    MaskFamily.STA: _score_sta,
    MaskFamily.SSTA: _score_ssta,
    MaskFamily.RADIAL: _score_radial,
    MaskFamily.VSA: _score_vsa,
}


def mask_digest(
    grid: Grid,
    block_shape: Grid,
    indptr: np.ndarray,
    indices: np.ndarray,
    block_token_counts: np.ndarray,
) -> str:
    """SHA-256 of the structure only; the family label is deliberately excluded."""
    header = {"block_shape": list(block_shape), "grid": list(grid), "layout": "block-csr-v1"}
    digest = hashlib.sha256(json.dumps(header, sort_keys=True).encode("ascii"))
    for array in (indptr, indices, block_token_counts):
        digest.update(len(array).to_bytes(8, "little"))
        digest.update(np.asarray(array).astype("<i8").tobytes())
    return digest.hexdigest()


def _check_geometry(grid: Grid, block_shape: Grid, density: Fraction) -> None:
    for axes in (grid, block_shape):
        if len(axes) != 3:
            raise ValueError("grid and block_shape must be (T, H, W)")
        if min(axes) < 1:
            raise ValueError("grid and block_shape axes must be positive")
    if not isinstance(density, Fraction):
        raise ValueError("density_target must be an exact Fraction")
    if density <= 0:
        raise ValueError("density_target must be positive")
    if density > 1:
        raise ValueError("density_target must not exceed one")


def build_block_csr_mask(
    family: MaskFamily, grid: Grid, block_shape: Grid, density_target: Fraction
) -> BlockCsrMask:
    """Keep the diagonal, then the best-ranked blocks up to the integer nnz target."""
    _check_geometry(grid, block_shape, density_target)
    blocks = block_grid_shape(grid, block_shape)
    count = int(np.prod(blocks))
    nnz = nearest_nnz(count, density_target)
    if nnz < count:
        raise ValueError(f"nnz target {nnz} cannot hold the {count} diagonal blocks")

    ids = np.arange(count, dtype=np.int64)
    key = _SCORES[family](blocks) * count + (ids[None, :] - ids[:, None]) % count
    np.fill_diagonal(key, -1)
    chosen = np.sort(np.argsort(key, axis=None, kind="stable")[:nnz])
    rows, indices = np.divmod(chosen, count)
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=count))]).astype(np.int64)
    counts = _token_counts(grid, block_shape)
    for array in (indptr, indices, counts):
        array.setflags(write=False)
    digest = mask_digest(grid, block_shape, indptr, indices, counts)
    return BlockCsrMask(family, grid, block_shape, density_target, indptr, indices, counts, digest)


def _check_sparsity(mask: BlockCsrMask, rows: np.ndarray) -> SparsityReport:
    """Test nnz with integers only; ``rows`` holds the row of each (unique) entry."""
    count, nnz = mask.block_count, len(mask.indices)
    p, q = mask.density_target.numerator, mask.density_target.denominator
    excess = q * nnz - p * count * count
    divisible = (p * count * count) % q == 0
    mode = (SparsityMode.NEAREST_INTEGER, SparsityMode.EXACT)[divisible]
    allowed = {SparsityMode.EXACT: 0, SparsityMode.NEAREST_INTEGER: q}[mode]
    if 2 * abs(excess) > allowed:
        raise ValueError(f"nnz {nnz} misses the integer sparsity target ({mode.value})")
    tokens = mask.block_token_counts
    kept_pairs = int(np.sum(tokens[rows] * tokens[mask.indices]))
    return SparsityReport(
        mode=mode,
        block_count=count,
        nnz=nnz,
        nnz_deviation=Fraction(excess, q),
        block_density=Fraction(nnz, count * count),
        token_density=Fraction(kept_pairs, int(tokens.sum()) ** 2),
    )


def validate_block_csr(mask: BlockCsrMask) -> SparsityReport:
    """Raise ValueError unless the mask is canonical and hits its density target."""
    _check_geometry(mask.grid, mask.block_shape, mask.density_target)
    count = int(np.prod(block_grid_shape(mask.grid, mask.block_shape)))
    if not np.array_equal(mask.block_token_counts, _token_counts(mask.grid, mask.block_shape)):
        raise ValueError("block token counts do not match the grid")
    if len(mask.indptr) != count + 1:
        raise ValueError("indptr length must be N + 1")
    if mask.indptr[0] != 0:
        raise ValueError("indptr must start at zero")
    if mask.indptr[-1] != len(mask.indices):
        raise ValueError("indptr must end at nnz")
    if np.any(np.diff(mask.indptr) < 0):
        raise ValueError("indptr must be monotone")
    if np.any(mask.indices < 0):
        raise ValueError("negative block index")
    if np.any(mask.indices >= count):
        raise ValueError("block index out of range")
    rows = np.repeat(np.arange(count), np.diff(mask.indptr))
    if np.any(np.diff(rows * count + mask.indices) <= 0):
        raise ValueError("indices must be strictly increasing within each row")
    if np.count_nonzero(rows == mask.indices) != count:
        raise ValueError("every diagonal block must be present")
    report = _check_sparsity(mask, rows)
    expected = mask_digest(
        mask.grid, mask.block_shape, mask.indptr, mask.indices, mask.block_token_counts
    )
    if mask.digest != expected:
        raise ValueError("mask digest does not match the CSR arrays")
    return report


def block_token_lists(mask: BlockCsrMask) -> list[np.ndarray]:
    """Token ids of each block, enumerated from the block's own axis ranges."""
    ranges = [
        [np.arange(start, min(start + step, size)) for start in range(0, size, step)]
        for size, step in zip(mask.grid, mask.block_shape, strict=True)
    ]
    _, height, width = mask.grid
    return [
        ((t[:, None, None] * height + h[None, :, None]) * width + w[None, None, :]).ravel()
        for t in ranges[0]
        for h in ranges[1]
        for w in ranges[2]
    ]
