from __future__ import annotations

import json
from dataclasses import fields, replace
from fractions import Fraction

import numpy as np
import pytest

from blocksparse_attn3d import comparators as cmp
from blocksparse_attn3d import masks, oracle, prologue
from blocksparse_attn3d import quant_reference as quant
from blocksparse_attn3d.masks import TARGET_DENSITY, MaskFamily, build_block_csr_mask
from blocksparse_attn3d.model_profiles import (
    MODEL_PROFILES,
    ModelId,
    NormKind,
    ProfileField,
    validate_profile,
)
from blocksparse_attn3d.oracle import Precision, verify_blocksparse_oracle

EXACT_GRID = (8, 10, 16)
RAGGED_GRID = (5, 9, 11)
BLOCK = (2, 2, 4)
FAMILIES = pytest.mark.parametrize("family", list(MaskFamily))
MODELS = pytest.mark.parametrize("model", list(ModelId))


def _mask(family, grid=EXACT_GRID, block=BLOCK):
    return build_block_csr_mask(family, grid, block, TARGET_DENSITY)


def _workload(model=ModelId.HUNYUAN_VIDEO_1_5, family=MaskFamily.STA, grid=EXACT_GRID):
    profile = MODEL_PROFILES[model]
    return oracle.make_oracle_workload(profile, family, grid, BLOCK, head_count=2, seed=7)


def _evaluate(work, mask, precision=Precision.FP32):
    coords = prologue.token_coordinates(work.grid)
    return oracle.evaluate_block_csr(work, mask, precision, coords)


def _redigest(mask, **changes):
    bad = replace(mask, **changes)
    arrays = (bad.indptr, bad.indices, bad.block_token_counts)
    return replace(bad, digest=masks.mask_digest(bad.grid, bad.block_shape, *arrays))


def _assert_canonical(mask):
    count = int(np.prod([-(-g // b) for g, b in zip(mask.grid, mask.block_shape, strict=True)]))
    assert mask.indptr[0] == 0 and mask.indptr[-1] == len(mask.indices)
    assert len(mask.indptr) == count + 1 and np.all(np.diff(mask.indptr) >= 0)
    pairs = set()
    for row in range(count):
        columns = mask.indices[mask.indptr[row] : mask.indptr[row + 1]].tolist()
        assert columns == sorted(set(columns)) and row in columns
        assert 0 <= columns[0] and columns[-1] < count
        pairs |= {(row, column) for column in columns}
    assert int(mask.block_token_counts.sum()) == int(np.prod(mask.grid))
    deviation = 100 * len(pairs) - 18 * count * count
    assert 2 * abs(deviation) <= 100
    assert count % 10 or deviation == 0
    report = masks.validate_block_csr(mask)
    assert (report.nnz, report.nnz_deviation) == (len(pairs), Fraction(deviation, 100))
    assert (report.mode is masks.SparsityMode.EXACT) == (count % 10 == 0)
    return report


@MODELS
def test_profiles_and_production_grids(model):
    profile = MODEL_PROFILES[model]
    validate_profile(profile)
    assert sum(profile.rope_split) == profile.head_dim
    unconfirmed = [f for f in ProfileField if f not in profile.confirmed_fields]
    assert unconfirmed and all(f"{f.value}=UNCONFIRMED" in profile.provenance for f in unconfirmed)
    for grid in profile.token_grids:
        built = [_mask(f, grid, masks.PRODUCTION_BLOCK_SHAPE) for f in MaskFamily]
        for mask in built:
            _assert_canonical(mask)
        assert len({mask.digest for mask in built}) == len(MaskFamily)


def test_declared_profile_facts():
    assert MODEL_PROFILES[ModelId.COGVIDEOX].norm_kind is NormKind.LAYER_NORM
    assert MODEL_PROFILES[ModelId.COGVIDEOX].rope_split == (16, 24, 24)
    assert MODEL_PROFILES[ModelId.HUNYUAN_VIDEO_1_5].rope_split == (16, 56, 56)
    assert MODEL_PROFILES[ModelId.WAN_2_1].token_grids == ((21, 30, 52), (21, 45, 80))
    assert not MODEL_PROFILES[ModelId.LTX_2_5].confirmed_fields


@FAMILIES
@pytest.mark.parametrize("grid", [EXACT_GRID, RAGGED_GRID, (7, 9, 13)])
def test_mask_is_canonical_and_repeatable(family, grid):
    mask = _mask(family, grid)
    report = _assert_canonical(mask)
    assert mask.digest == _mask(family, grid).digest
    tokens = np.concatenate(masks.block_token_lists(mask))
    assert np.array_equal(np.sort(tokens), np.arange(np.prod(grid)))
    dense = oracle.expand_dense_mask(mask)
    assert report.token_density == Fraction(int(dense.sum()), dense.size)


def test_families_differ_and_bad_requests_raise():
    assert len({_mask(family).digest for family in MaskFamily}) == len(MaskFamily)
    with pytest.raises(ValueError, match="diagonal"):
        _mask(MaskFamily.STA, (1, 1, 4), (1, 1, 1))
    with pytest.raises(ValueError, match="Fraction"):
        build_block_csr_mask(MaskFamily.STA, EXACT_GRID, BLOCK, 0.18)


@MODELS
def test_prologue_equivalence_and_norm_preservation(model):
    work = _workload(model, grid=RAGGED_GRID)
    coords = prologue.token_coordinates(RAGGED_GRID)
    fused = prologue.fused_prologue(work.q, work.q_norm, work.profile, coords)
    unfused = prologue.unfused_prologue(work.q, work.q_norm, work.profile, coords)
    assert fused.dtype == unfused.dtype == np.float32
    assert np.max(np.abs(fused - unfused)) <= 2e-6
    normalized = prologue.normalize(work.q, work.q_norm, work.profile)
    before = np.hypot(normalized[..., 0::2], normalized[..., 1::2])
    after = np.hypot(unfused[..., 0::2], unfused[..., 1::2])
    np.testing.assert_allclose(after, before, rtol=5e-7, atol=1e-7)


@FAMILIES
@pytest.mark.parametrize("model", [ModelId.WAN_2_1, ModelId.HUNYUAN_VIDEO_1_5, ModelId.COGVIDEOX])
@pytest.mark.parametrize("grid", [EXACT_GRID, RAGGED_GRID])
def test_block_csr_matches_dense_oracle(family, model, grid):
    work = _workload(model, family, grid)
    mask = _mask(family, grid)
    for precision in Precision:
        report = verify_blocksparse_oracle(work, mask, _evaluate(work, mask, precision), precision)
        assert report.l_inf <= {"FP32": 1e-6, "FP16": 5e-4, "BF16": 2e-3}[precision]
        assert report.cos_sim >= 0.999995 and report.mask_digest == mask.digest
        assert 0.24 < report.v_amplitude <= 0.25


@FAMILIES
def test_masked_out_values_cannot_leak(family):
    work, mask = _workload(family=family), _mask(family)
    tokens = masks.block_token_lists(mask)
    column = mask.block_count // 2
    seen = [column in mask.indices[a:b] for a, b in zip(mask.indptr, mask.indptr[1:], strict=False)]
    v = work.v.copy()
    v[:, tokens[column]] = np.float32(0.125) - v[:, tokens[column]]
    changed = replace(work, v=v)
    for run in (lambda w: _evaluate(w, mask), oracle.dense_reference_output):
        before, after = run(work), run(changed)
        same = [np.array_equal(before[:, ids], after[:, ids]) for ids in tokens]
        assert same == [not hit for hit in seen] and any(same)


def test_corrupted_inputs_are_rejected():
    work, mask = _workload(), _mask(MaskFamily.STA)
    good = _evaluate(work, mask)
    verify_blocksparse_oracle(work, mask, good, Precision.FP32)

    at = int(np.flatnonzero(mask.indices[: mask.indptr[1]] != 0)[0])
    indptr = mask.indptr - (np.arange(len(mask.indptr)) > 0)
    dropped = _redigest(mask, indptr=indptr, indices=np.delete(mask.indices, at))
    swapped = mask.indices.copy()
    swapped[:2] = swapped[1::-1]
    bad_masks = {
        "sparsity target": dropped,
        "strictly increasing": _redigest(mask, indices=swapped),
        "does not match the CSR": replace(mask, digest="0" * 64),
        "differs from the workload": _mask(MaskFamily.VSA),
    }
    for message, bad in bad_masks.items():
        with pytest.raises(ValueError, match=message):
            verify_blocksparse_oracle(work, bad, good, Precision.FP32)

    coords = prologue.token_coordinates(work.grid)[:, [0, 2, 1]]
    for precision in Precision:
        axis_swapped = oracle.evaluate_block_csr(work, mask, precision, coords)
        perturbed = _evaluate(work, mask, precision)
        perturbed[0, 3, 5] = 0.5
        for bad_output in (axis_swapped, perturbed):
            with pytest.raises(ValueError, match="L_inf"):
                verify_blocksparse_oracle(work, mask, bad_output, precision)
    with pytest.raises(ValueError, match="V amplitude"):
        verify_blocksparse_oracle(replace(work, v=work.v * 2), mask, good, Precision.FP32)
    with pytest.raises(ValueError, match="too small"):
        verify_blocksparse_oracle(replace(work, v=work.v * 0), mask, good * 0, Precision.FP32)


def test_storage_rounding_vectors():
    x = np.array([1 + 2**-8, 1 + 3 * 2**-8, -1 - 2**-8 - 2**-20, np.inf, np.nan], np.float32)
    expected = np.array([1, 1 + 2**-6, -1 - 2**-7, np.inf, np.nan], np.float32)
    np.testing.assert_array_equal(oracle.round_to_bf16(x), expected)
    ties = np.array([1 + 2**-11, 1 + 3 * 2**-11], np.float32)
    np.testing.assert_array_equal(oracle.round_to_fp16(ties), [1, 1 + 2**-9])


def test_int8_and_e4m3_hand_vectors():
    x = np.array([[-254.0, 1.0, 3.0, 5.0, 254.0]], np.float32)
    scale = quant.symmetric_scale(x, 127)
    assert scale.item() == 2.0 and quant.symmetric_scale(x * 0, 127).item() == 1.0
    assert quant.quantize_int8(x, scale).tolist() == [[-127, 0, 2, 2, 127]]
    assert quant.quantize_int8(x, np.float32(1)).tolist() == [[-127, 1, 3, 5, 127]]
    assert quant.quantize_uint8_probability(np.array([0, 0.5, 1])).tolist() == [0, 128, 255]
    # Codes [2, -127] . [127, 1] = 127; scales 0.5 * 2 and 1/sqrt(2) follow.
    q, k = np.array([[1.0, -63.5]], np.float32), np.array([[254.0, 2.0]], np.float32)
    logits = quant.int8_logits(q, k, np.float32(0.5), np.float32(2))
    assert logits.item() == np.float32(127) * np.float32(1 / np.sqrt(2))

    table = [  # input, E4M3 value, bit pattern
        (0.0, 0.0, 0x00), (1.0, 1.0, 0x38), (1.0625, 1.0, 0x38), (1.1875, 1.25, 0x3A),
        (-1.5, -1.5, 0xBC), (2**-10, 0.0, 0x00), (3 * 2**-10, 2**-8, 0x02),
        (2**-6, 2**-6, 0x08), (432.0, 448.0, 0x7E), (448.0, 448.0, 0x7E),
        (464.0, 448.0, 0x7E), (1e6, 448.0, 0x7E), (-np.inf, -448.0, 0xFE),
    ]
    source, value, bits = (np.array(column) for column in zip(*table, strict=True))
    np.testing.assert_array_equal(quant.round_to_e4m3(source), value)
    np.testing.assert_array_equal(quant.encode_e4m3(source), bits)


@pytest.mark.parametrize("mode", list(quant.QuantMode))
def test_quantized_error_is_information_only(mode):
    work, mask = _workload(grid=RAGGED_GRID), _mask(MaskFamily.STA, RAGGED_GRID)
    coords = prologue.token_coordinates(RAGGED_GRID)
    q = prologue.fused_prologue(work.q, work.q_norm, work.profile, coords)
    k = prologue.fused_prologue(work.k, work.k_norm, work.profile, coords)
    output = quant.quantized_block_csr_sdpa(q, k, work.v, mask, mode)
    report = quant.report_quant_error(mode, output, oracle.dense_reference_output(work), mask)
    assert report.role is quant.ErrorRole.INFORMATION_ONLY and report.mask_digest == mask.digest
    assert 0 < report.l_inf < 0.25 and report.cos_sim > 0.99
    assert not [f.name for f in fields(report) if "limit" in f.name]


def _comparison():
    work = cmp.ComparisonWorkload(_mask(MaskFamily.RADIAL), 2, 128, Precision.FP16)
    shape = (2, 1280, 128)
    samples = (90.0, 10.0, 11.0, 9.0, 10.0)
    arch = cmp.GpuArch.ADA_SM89
    return work, cmp.TimingSamples(work.mask.digest, shape, Precision.FP16, arch, samples)


def test_unmeasured_report_is_byte_identical(tmp_path, monkeypatch):
    work, _ = _comparison()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    first = cmp.emit_comparator_report(work, cmp.GpuArch.ADA_SM89, None, [])
    (tmp_path / "again").mkdir()
    second = cmp.emit_comparator_report(work, cmp.GpuArch.ADA_SM89, None, [], tmp_path / "again")
    assert first.parent == tmp_path and first != second
    assert first.read_bytes() == second.read_bytes()
    rows = json.loads(first.read_bytes())["comparators"]
    assert [row["comparator"] for row in rows] == [c.value for c in cmp.ComparatorId]
    assert {row["mask_digest"] for row in rows} == {work.mask.digest}
    assert [row["evidence"] for row in rows] == ["NOT_MEASURED"] * 3 + ["UNSUPPORTED_ON_ARCH"]
    assert all(row["speedup"] is None and row["median_us"] is None for row in rows)


def test_measured_rows_use_medians_and_decompose_speedup(tmp_path):
    work, candidate = _comparison()
    dense = replace(candidate, samples_us=(80.0, 79.0, 500.0))
    timed = [(cmp.ComparatorId.FLASH_ATTENTION_2_DENSE, dense)]
    path = cmp.emit_comparator_report(work, candidate.arch, candidate, timed, tmp_path)
    report = json.loads(path.read_bytes())
    row = report["comparators"][1]
    assert (report["candidate"]["median_us"], row["median_us"], row["speedup"]) == (10, 80, 8)
    assert row["evidence"] == "MEASURED" and row["sparsity_factor"] == pytest.approx(100 / 18)
    assert row["kernel_efficiency_factor"] == pytest.approx(8 * 0.18)
    path = cmp.emit_comparator_report(work, candidate.arch, None, timed, tmp_path)
    assert json.loads(path.read_bytes())["comparators"][1]["speedup"] is None

    mismatches = {
        "digest": replace(dense, mask_digest=_mask(MaskFamily.STA).digest),
        "shape": replace(dense, shape=(1, 1280, 128)),
        "dtype": replace(dense, dtype=Precision.BF16),
        "architecture": replace(dense, arch=cmp.GpuArch.AMPERE_SM86),
        "raw samples": replace(dense, samples_us=(80.0,)),
        "positive": replace(dense, samples_us=(80.0, 0.0, 80.0)),
    }
    for message, bad in mismatches.items():
        rows = [(cmp.ComparatorId.FLASH_ATTENTION_2_DENSE, bad)]
        with pytest.raises(ValueError, match=message):
            cmp.emit_comparator_report(work, candidate.arch, candidate, rows, tmp_path)
    rows = [(cmp.ComparatorId.SAGE_ATTENTION_3_DENSE, dense)]
    with pytest.raises(ValueError, match="unsupported"):
        cmp.emit_comparator_report(work, candidate.arch, candidate, rows, tmp_path)
