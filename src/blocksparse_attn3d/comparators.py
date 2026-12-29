"""Comparator specifications, timing ingestion and the canonical JSON report.

This module never times anything and never estimates a time.  A speedup exists
only when raw device samples for both the comparator and the block-sparse
candidate were supplied for the same mask digest, shape, dtype and architecture.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from fractions import Fraction
from pathlib import Path

from blocksparse_attn3d.masks import BlockCsrMask, SparsityReport, validate_block_csr
from blocksparse_attn3d.oracle import Precision

MIN_TIMING_SAMPLES = 3


class EvidenceKind(StrEnum):
    """PROJECTED is reserved vocabulary: this module never emits it."""

    MEASURED = "MEASURED"
    PROJECTED = "PROJECTED"
    NOT_MEASURED = "NOT_MEASURED"
    UNSUPPORTED_ON_ARCH = "UNSUPPORTED_ON_ARCH"


class ComparatorId(StrEnum):
    FLEX_ATTENTION_TRITON_BLOCKMASK = "FLEX_ATTENTION_TRITON_BLOCKMASK"
    FLASH_ATTENTION_2_DENSE = "FLASH_ATTENTION_2_DENSE"
    SAGE_ATTENTION_2PP_DENSE = "SAGE_ATTENTION_2PP_DENSE"
    SAGE_ATTENTION_3_DENSE = "SAGE_ATTENTION_3_DENSE"


class GpuArch(StrEnum):
    AMPERE_SM86 = "AMPERE_SM86"
    ADA_SM89 = "ADA_SM89"
    BLACKWELL_SM120 = "BLACKWELL_SM120"


class WorkKind(StrEnum):
    """SPARSE runs the shared mask; DENSE computes every token pair."""

    SPARSE = "SPARSE"
    DENSE = "DENSE"


@dataclass(frozen=True)
class ComparatorSpec:
    work: WorkKind
    arithmetic: str
    supported_archs: frozenset[GpuArch]


CAPABILITY_PROVENANCE = "UNCONFIRMED: not checked against vendor or upstream documentation"

COMPARATOR_SPECS: dict[ComparatorId, ComparatorSpec] = {
    ComparatorId.FLEX_ATTENTION_TRITON_BLOCKMASK: ComparatorSpec(
        WorkKind.SPARSE, "FP16 or BF16", frozenset(GpuArch)
    ),
    ComparatorId.FLASH_ATTENTION_2_DENSE: ComparatorSpec(
        WorkKind.DENSE, "FP16 or BF16", frozenset(GpuArch)
    ),
    ComparatorId.SAGE_ATTENTION_2PP_DENSE: ComparatorSpec(
        WorkKind.DENSE,
        "INT8 Q/K with FP8 P/V",
        frozenset({GpuArch.ADA_SM89, GpuArch.BLACKWELL_SM120}),
    ),
    ComparatorId.SAGE_ATTENTION_3_DENSE: ComparatorSpec(
        WorkKind.DENSE, "FP4 microscaling", frozenset({GpuArch.BLACKWELL_SM120})
    ),
}


@dataclass(frozen=True)
class ComparisonWorkload:
    """The one workload every row of a report refers to."""

    mask: BlockCsrMask
    head_count: int
    head_dim: int
    dtype: Precision

    @property
    def shape(self) -> tuple[int, int, int]:
        """(heads, tokens, head_dim)."""
        return self.head_count, math.prod(self.mask.grid), self.head_dim


@dataclass(frozen=True)
class TimingSamples:
    """Raw per-run device times in microseconds, measured outside this package.

    ``dtype`` is the storage type of the workload's Q, K and V, not the internal
    arithmetic of a comparator that quantizes them.
    """

    mask_digest: str
    shape: tuple[int, int, int]
    dtype: Precision
    arch: GpuArch
    samples_us: tuple[float, ...]


@dataclass(frozen=True)
class TimingSummary:
    median_us: float
    sample_count: int
    samples_sha256: str


def ingest_timing_samples(
    workload: ComparisonWorkload, arch: GpuArch, timing: TimingSamples
) -> TimingSummary:
    """Check that samples belong to the workload, then reduce them to a median."""
    if timing.mask_digest != workload.mask.digest:
        raise ValueError("timing mask digest differs from the reference workload")
    if timing.shape != workload.shape:
        raise ValueError("timing shape differs from the reference workload")
    if timing.dtype != workload.dtype:
        raise ValueError("timing dtype differs from the reference workload")
    if timing.arch != arch:
        raise ValueError("timing architecture differs from the report architecture")
    if len(timing.samples_us) < MIN_TIMING_SAMPLES:
        raise ValueError(f"at least {MIN_TIMING_SAMPLES} raw samples are required")
    if not all(math.isfinite(sample) for sample in timing.samples_us):
        raise ValueError("timing samples must be finite")
    if min(timing.samples_us) <= 0:
        raise ValueError("timing samples must be positive")
    samples = [float(sample) for sample in timing.samples_us]
    return TimingSummary(
        median_us=float(statistics.median(samples)),
        sample_count=len(samples),
        samples_sha256=hashlib.sha256(json.dumps(samples).encode("ascii")).hexdigest(),
    )


def _speedup_fields(speedup: float, work: WorkKind, sparsity: SparsityReport) -> dict[str, float]:
    """speedup = sparsity factor * kernel efficiency; on equal work the first is one."""
    factor = {WorkKind.SPARSE: 1.0, WorkKind.DENSE: float(1 / sparsity.block_density)}[work]
    return {
        "kernel_efficiency_factor": speedup / factor,
        "sparsity_factor": factor,
        "speedup": speedup,
    }


def _ratio(value: Fraction) -> dict[str, int]:
    return {"denominator": value.denominator, "numerator": value.numerator}


def _timing_fields(timing: TimingSummary | None, absent: EvidenceKind) -> dict[str, object]:
    if timing is None:
        empty = {"median_us": None, "sample_count": 0, "samples_sha256": None}
        return {"evidence": absent.value, **empty}
    return {"evidence": EvidenceKind.MEASURED.value, **asdict(timing)}


def _comparator_row(
    comparator: ComparatorId,
    workload: ComparisonWorkload,
    arch: GpuArch,
    sparsity: SparsityReport,
    timing: TimingSummary | None,
    candidate: TimingSummary | None,
) -> dict[str, object]:
    spec = COMPARATOR_SPECS[comparator]
    supported = arch in spec.supported_archs
    if timing is not None and not supported:
        raise ValueError(f"{comparator.value} has samples but is unsupported on {arch.value}")
    absent = (EvidenceKind.UNSUPPORTED_ON_ARCH, EvidenceKind.NOT_MEASURED)[supported]
    row: dict[str, object] = {
        "arithmetic": spec.arithmetic,
        "comparator": comparator.value,
        "kernel_efficiency_factor": None,
        "mask_digest": workload.mask.digest,
        "sparsity_factor": None,
        "speedup": None,
        "work": spec.work.value,
        **_timing_fields(timing, absent),
    }
    if timing is not None and candidate is not None:
        row |= _speedup_fields(timing.median_us / candidate.median_us, spec.work, sparsity)
    return row


def canonical_json_bytes(payload: object) -> bytes:
    """Sorted keys, no whitespace, ASCII only, NaN rejected, one trailing newline."""
    text = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return text.encode("ascii") + b"\n"


def emit_comparator_report(
    workload: ComparisonWorkload,
    arch: GpuArch,
    candidate_timing: TimingSamples | None,
    comparator_timings: Sequence[tuple[ComparatorId, TimingSamples]],
    scratch_dir: Path | None = None,
) -> Path:
    """Write the canonical report, by default under TMPDIR, and return its path."""
    sparsity = validate_block_csr(workload.mask)
    timings = dict(comparator_timings)
    if len(timings) != len(comparator_timings):
        raise ValueError("each comparator may be timed only once per report")
    summaries = {
        comparator: ingest_timing_samples(workload, arch, timing)
        for comparator, timing in timings.items()
    }
    candidate = None
    if candidate_timing is not None:
        candidate = ingest_timing_samples(workload, arch, candidate_timing)
    payload = {
        "arch": arch.value,
        "candidate": _timing_fields(candidate, EvidenceKind.NOT_MEASURED),
        "capability_provenance": CAPABILITY_PROVENANCE,
        "capability_table": {
            comparator.value: {known.value: known in spec.supported_archs for known in GpuArch}
            for comparator, spec in COMPARATOR_SPECS.items()
        },
        "comparators": [
            _comparator_row(
                comparator, workload, arch, sparsity, summaries.get(comparator), candidate
            )
            for comparator in ComparatorId
        ],
        "schema": "comparator-report-v1",
        "speedup_targets": {
            "envelopes": [[4.0, 11.1], [2.5, 6.8]],
            "status": "reference speedup targets, not measurements",
        },
        "workload": {
            "block_count": sparsity.block_count,
            "block_density": _ratio(sparsity.block_density),
            "block_shape": list(workload.mask.block_shape),
            "dtype": workload.dtype.value,
            "family": workload.mask.family.value,
            "grid": list(workload.mask.grid),
            "mask_digest": workload.mask.digest,
            "nnz": sparsity.nnz,
            "nnz_deviation": _ratio(sparsity.nnz_deviation),
            "shape": list(workload.shape),
            "sparsity_mode": sparsity.mode.value,
            "token_density": _ratio(sparsity.token_density),
        },
    }
    directory = scratch_dir or Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
    path = directory / f"comparator_report_{workload.mask.digest[:16]}_{arch.value}.json"
    path.write_bytes(canonical_json_bytes(payload))
    return path
