from __future__ import annotations

import ctypes
import json
import shutil
import subprocess

import numpy as np
import pytest

from blocksparse_attn3d import MODEL_PROFILES, MaskFamily, ModelId, QuantMode
from blocksparse_attn3d import build_gate as gate
from blocksparse_attn3d import engine_abi as abi
from blocksparse_attn3d import oracle, prologue
from blocksparse_attn3d.build_gate import HostVariant, StageId, TargetArch
from blocksparse_attn3d.engine_abi import NativeStatus

DEVICE_STAGES = (StageId.CUDA_COMPILE, StageId.DEVICE_EXECUTION, StageId.COMPUTE_SANITIZER)
RAGGED_GRID = (5, 9, 11)


def _repo_files():
    root = gate.NATIVE_ROOT.parent
    return {path for top in ("native", "src", "tests") for path in (root / top).rglob("*")}


@pytest.fixture(scope="module")
def built():
    before = _repo_files()
    report = gate.run_build_gate(opt_level=2)
    assert _repo_files() == before
    return report


@pytest.fixture(scope="module")
def library(built):
    return abi.load_host_library(built.library_path)


def _workload(model=ModelId.WAN_2_1):
    profile, family = MODEL_PROFILES[model], MaskFamily.RADIAL
    work = oracle.make_oracle_workload(
        profile, family, RAGGED_GRID, (2, 2, 4), head_count=2, seed=3
    )
    return work, oracle.workload_mask(work)


def test_gate_verifies_host_and_only_plans_device_stages(built):
    summary = json.loads(built.summary_path.read_bytes())
    status = {stage: record["status"] for stage, record in summary["stages"].items()}
    assert (built.verdict, summary["verdict"]) == ("HOST_VERIFIED", "HOST_VERIFIED")
    assert status == {
        **dict.fromkeys(("HOST_BUILD", "HOST_SANITIZER", "SEEDED_DEFECT"), "PASSED"),
        "LEAK_CHECK": "DEFERRED_UNDER_TRACE",
        **dict.fromkeys(DEVICE_STAGES, "DEVICE_NOT_EXECUTED"),
    }
    planned = [json.dumps(summary["stages"][stage]["commands"]) for stage in DEVICE_STAGES]
    assert all(arch in commands for commands in planned for arch in TargetArch)
    assert {(item["arch"], item["path"]) for item in summary["unimplemented_paths"]} == {
        (arch.value, traits.mma_path.value) for arch, traits in gate.ARCH_TRAITS.items()
    }
    text = built.summary_path.read_text() + built.manifest_path.read_text()
    for host_path in (built.library_path.parent, gate.NATIVE_ROOT.parent):
        assert str(host_path) not in text


def test_missing_compiler_fails(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    report = gate.run_build_gate()
    assert report.verdict is gate.GateVerdict.FAILED
    assert report.stages[StageId.HOST_BUILD].status is gate.StageStatus.TOOLCHAIN_ABSENT
    assert not report.library_path.exists()


def test_native_output_matches_dense_oracle(built):
    reports = abi.run_host_abi_parity(built.library_path)
    grids = ((8, 10, 16), RAGGED_GRID)
    assert {key[1:] for key in reports} == {(grid, item) for grid in grids for item in MaskFamily}
    assert all(report.l_inf <= 5e-4 for report in reports.values())
    assert all(report.cos_sim >= 0.999995 for report in reports.values())


@pytest.mark.parametrize("model", [ModelId.WAN_2_1, ModelId.HUNYUAN_VIDEO_1_5, ModelId.COGVIDEOX])
def test_native_prologue_matches_unfused_reference(library, model):
    work, mask = _workload(model)
    coords = prologue.token_coordinates(work.grid)
    fused_q, fused_k = abi.native_prologue(library, work, mask)
    for fused, x, norm in ((fused_q, work.q, work.q_norm), (fused_k, work.k, work.k_norm)):
        expected = prologue.unfused_prologue(x, norm, work.profile, coords)
        assert np.max(np.abs(fused - expected)) <= 1e-5


def test_ctypes_layout_equals_compiled_layout(library):
    assert library.bsa_request_size() == ctypes.sizeof(abi.BsaRequest)
    fields = [(name, getattr(abi.BsaRequest, name)) for name, _ in abi.BsaRequest._fields_]
    assert abi.native_layout(library) == [(name, item.offset, item.size) for name, item in fields]


def _set_item(name, index, value):
    return lambda call: call.arrays[name].__setitem__(index, value)


MALFORMED = {
    NativeStatus.NULL_POINTER: lambda call: setattr(call.request, "v", None),
    NativeStatus.ABI_VERSION_MISMATCH: lambda call: setattr(call.request, "abi_version", 2),
    NativeStatus.BAD_ROPE_SPLIT: lambda call: call.request.rope_split.__setitem__(0, 42),
    NativeStatus.BAD_TOKEN_OFFSETS: _set_item("block_token_offsets", 1, 7),
    NativeStatus.INDPTR_NOT_MONOTONE: _set_item("indptr", 1, 2**62),
    NativeStatus.INDEX_OUT_OF_RANGE: _set_item("indices", -1, 2**40),
    NativeStatus.ROW_NOT_SORTED: _set_item("indices", 1, 0),
}


@pytest.mark.parametrize("status", list(MALFORMED))
def test_malformed_request_has_distinct_status(library, status):
    call = abi.make_native_call(*_workload())
    MALFORMED[status](call)
    assert library.bsa_host_attention(call.request) == status
    assert np.isnan(call.out).all()


@pytest.mark.parametrize("opt_level", range(4))
def test_flags_derive_from_opt_level(opt_level):
    commands = [gate.host_command("cxx", item, opt_level, "out") for item in HostVariant]
    commands += [cmd for arch in TargetArch for cmd in gate.nvcc_commands(arch, opt_level)]
    found = [[part for part in command if part.startswith("-O")] for command in commands]
    assert found == [[f"-O{opt_level}"]] * 13
    assert ["-DBSA_SELFCHECK_SEEDED_OOB" in command for command in commands].index(True) == 2


@pytest.mark.parametrize("opt_level", [-1, 4, True, 2.0, "2"])
def test_invalid_opt_level_is_rejected(opt_level):
    with pytest.raises(ValueError, match="opt_level"):
        gate.run_build_gate(opt_level=opt_level)


def test_arch_traits_assign_each_path_to_its_targets():
    paths = {arch.value: traits.mma_path.value for arch, traits in gate.ARCH_TRAITS.items()}
    warp = dict.fromkeys(("sm_86", "sm_89", "sm_120"), "mma.sync")
    assert paths == warp | {"sm_90a": "wgmma", "sm_100a": "tcgen05"}
    fp8 = {arch for arch, row in gate.ARCH_TRAITS.items() if QuantMode.FP8 in row.quant_modes}
    assert set(TargetArch) - fp8 == {TargetArch.SM_86}
    kernel = (gate.NATIVE_ROOT / gate.CUDA_SOURCE).read_text()
    assert "#include <bsa/attention_core.hpp>" in kernel and "bsa::attend_tile(" in kernel
    assert "std::exp" not in kernel and "sqrt" not in kernel


def test_manifest_tracks_sources_and_parity_catches_wrong_arithmetic(built, tmp_path):
    copy = tmp_path / "native"
    # Contents only, no mode bits: the source tree may be mounted read-only.
    shutil.copytree(gate.NATIVE_ROOT, copy, copy_function=shutil.copyfile)
    compiler = gate.discover_host_compiler()
    original = built.manifest_path.read_bytes()
    assert gate.build_manifest(copy, compiler, 2) == original
    core = copy / "include/bsa/attention_core.hpp"
    # One byte: the accumulator is no longer rescaled to the new peak.
    core.write_text(core.read_text().replace("acc[i] * s.rescale", "acc[i] + s.rescale"))
    before = json.loads(original)["sources"]
    after = json.loads(gate.build_manifest(copy, compiler, 2))["sources"]
    changed = [new[0] for new, old in zip(after, before, strict=True) if new != old]
    assert changed == ["native/include/bsa/attention_core.hpp"]
    product = tmp_path / "wrong.so"
    command = gate.host_command(compiler.executable, HostVariant.LIBRARY, 2, str(product))
    subprocess.run(command, cwd=copy, check=True)
    with pytest.raises(ValueError, match="L_inf"):
        abi.run_host_abi_parity(product)
