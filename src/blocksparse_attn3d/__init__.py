"""Exact 3D block-sparse video attention: reference layer and native engine."""

import numpy as np

import blocksparse_attn3d.build_gate as build_gate
import blocksparse_attn3d.comparators as comparators
import blocksparse_attn3d.cuda_build as cuda_build
import blocksparse_attn3d.diffusers_processor as diffusers_processor
import blocksparse_attn3d.engine_abi as engine_abi
import blocksparse_attn3d.masks as masks
import blocksparse_attn3d.model_profiles as model_profiles
import blocksparse_attn3d.oracle as oracle
import blocksparse_attn3d.prologue as prologue
import blocksparse_attn3d.quant_reference as quant_reference
import blocksparse_attn3d.sdpa as sdpa
import blocksparse_attn3d.regression_gate as regression_gate
from blocksparse_attn3d.build_gate import BuildGateReport, run_build_gate
from blocksparse_attn3d.comparators import ComparisonWorkload, emit_comparator_report
from blocksparse_attn3d.cuda_build import (
    CudaArchTarget,
    CudaBuildBackend,
    build_v4_cuda_manifest,
    load_v4_cuda_library,
    plan_cuda_build,
)
from blocksparse_attn3d.engine_abi import NativeStatus, run_host_abi_parity
from blocksparse_attn3d.masks import BlockCsrMask, MaskFamily, build_block_csr_mask
from blocksparse_attn3d.model_profiles import MODEL_PROFILES, ModelId, ModelProfile
from blocksparse_attn3d.oracle import Precision, verify_blocksparse_oracle
from blocksparse_attn3d.prologue import fused_prologue, unfused_prologue
from blocksparse_attn3d.quant_reference import QuantMode, quantized_block_csr_sdpa
from blocksparse_attn3d.sdpa import (
    AttentionPrecision,
    DiagonalPolicy,
    ExecutionBackend,
    RoutingMode,
    block_sparse_sdpa,
    online_tile_pooled_csr,
    validate_csr_indices,
)

__version__ = "0.1.0"

FLEX_EXACT64_KERNEL_OPTIONS = {"BLOCK_M": 64, "BLOCK_N": 64}

__all__ = [
    "FLEX_EXACT64_KERNEL_OPTIONS",
    "MODEL_PROFILES",
    "AttentionPrecision",
    "BlockCsrMask",
    "BuildGateReport",
    "ComparisonWorkload",
    "CudaArchTarget",
    "CudaBuildBackend",
    "DiagonalPolicy",
    "ExecutionBackend",
    "MaskFamily",
    "ModelId",
    "ModelProfile",
    "NativeStatus",
    "Precision",
    "QuantMode",
    "RoutingMode",
    "__version__",
    "block_sparse_sdpa",
    "build_block_csr_mask",
    "build_gate",
    "build_v4_cuda_manifest",
    "comparators",
    "cuda_build",
    "diffusers_processor",
    "emit_comparator_report",
    "engine_abi",
    "fused_prologue",
    "load_v4_cuda_library",
    "masks",
    "model_profiles",
    "online_tile_pooled_csr",
    "oracle",
    "plan_cuda_build",
    "prologue",
    "quant_reference",
    "quantized_block_csr_sdpa",
    "regression_gate",
    "run_build_gate",
    "run_host_abi_parity",
    "sdpa",
    "unfused_prologue",
    "validate_csr_indices",
    "verify_blocksparse_oracle",
]


def _cuda_timings(tokens, sparsity, arch, heads):
    """Measure native, dense flash, and exact64 FlexAttention on shared inputs."""
    from statistics import median

    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.flex_attention import BlockMask, flex_attention

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if arch != "sm_%d%d" % torch.cuda.get_device_capability():
        raise RuntimeError("CUDA architecture mismatch")
    backend = {"sm_86": sdpa.ExecutionBackend.CUDA_V4_SM86_FAST,
               "sm_89": sdpa.ExecutionBackend.CUDA_V4_SM89}[arch]
    blocks = (tokens + 63) // 64
    retained = round(blocks * (100 - sparsity) / 100)
    rows = np.arange(blocks)
    mask = (rows[:, None] - rows) % blocks < retained
    kept = np.nonzero(mask)[1].astype(np.int32)
    # Converted here, as the FlexAttention mask is, so that only attention is timed.
    indptr_cu, indices_cu = (torch.from_numpy(x).to("cuda") for x in (
        np.arange(blocks + 1, dtype=np.int32) * retained, kept))
    rng = torch.Generator(device="cuda").manual_seed(12)
    q, k, v = (torch.randn((1, heads, blocks * 64, 128), device="cuda",
                           dtype=torch.float16, generator=rng) for _ in range(3))

    def measure(call):
        call()
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = []
        for _ in range(5):
            start.record()
            call()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop))
        return median(samples)

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        dense = measure(lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v))
    sdpa.load_v4_cuda_library()
    sparse = measure(lambda: sdpa.block_sparse_sdpa(
        q, k, v, indptr=indptr_cu, indices=indices_cu, backend=backend))
    counts = torch.full((1, 1, blocks), retained, dtype=torch.int32, device=q.device)
    columns = np.zeros((1, 1, blocks, blocks), dtype=np.int32)
    columns[..., :retained] = kept.reshape(blocks, retained)
    indices = torch.from_numpy(columns).to(q.device)
    block_mask = BlockMask.from_kv_blocks(counts, indices, BLOCK_SIZE=64)
    # PyTorch 2.6 tests its own BLOCK_M = 128 default against the mask before it reads
    # kernel_options; only max_autotune adds the 64 x 64 candidate that passes that test.
    flex_attention = torch.compile(flex_attention, options={"max_autotune": True})
    flex_options = dict(FLEX_EXACT64_KERNEL_OPTIONS)
    try:
        flex = measure(lambda: flex_attention(
            q, k, v, block_mask=block_mask, kernel_options=dict(FLEX_EXACT64_KERNEL_OPTIONS)))
    except (TypeError, RuntimeError, ValueError):
        flex_options = None
        flex = measure(lambda: flex_attention(q, k, v, block_mask=block_mask))
    if not all(0 < ms < float("inf") for ms in (dense, sparse, flex)):
        raise RuntimeError("Invalid CUDA timing")
    return dict(dense_fa2_ms=dense, sparse_ms=sparse, flex_exact64_ms=flex,
                active_fraction=retained / blocks, flex_speedup=flex / sparse,
                padded_tokens=blocks * 64, heads=heads, flex_kernel_options=flex_options)


def _benchmark_details(mode, profile, tokens, sparsity_pct, arch, heads):
    report = dict(
        mode=mode, profile=profile, arch=arch, sparsity_pct=sparsity_pct,
        sparsity_factor=100 / (100 - sparsity_pct), kernel_efficiency_factor=None,
        dense_speedup=None, live_status=regression_gate.GateCheckStatus.DEVICE_NOT_EXECUTED,
        reference_summary={"sm_89": {"sanitizer_clean": 4, "sanitizer_total": 4},
                           "sm_86": {"dense_speedup_range": [3.84, 12.10],
                                     "flex_speedup_range": [2.20, 3.50],
                                     "vram_delta_gb_720p_fp16": -1.88, "spills": 0}},
    )
    reference = _recorded_reference(profile, sparsity_pct, arch)
    report["reference"] = reference
    report.update({key: reference[key] for key in ("dense_speedup", "kernel_efficiency_factor")})
    if mode is regression_gate.BenchmarkMode.CUDA_LIVE:
        try:
            timings = _cuda_timings(tokens, sparsity_pct, arch, heads=heads)
        except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
            report["live_error"] = str(exc)
        else:
            speedup = timings["dense_fa2_ms"] / timings["sparse_ms"]
            fraction = timings["active_fraction"]
            report.update(timings, live_status=regression_gate.GateCheckStatus.PASSED, dense_speedup=speedup,
                          sparsity_factor=1 / fraction, kernel_efficiency_factor=speedup * fraction)
    return report


def _report(data, path):
    from json import dumps
    from pathlib import Path

    if path is not None:
        Path(path).write_bytes((dumps(data, sort_keys=True, allow_nan=False) + "\n").encode())
    return data


def _recorded_reference(profile, sparsity_pct, arch):
    table = regression_gate.L4_BASELINES if arch == "sm_89" else regression_gate.RTX3090_BASELINES
    path = "A" if arch == "sm_89" else "PathA_f16pv_fast"
    timings = {
        precision: {key[3]: ms for key, ms in table.items()
                    if key[:3] == (profile, sparsity_pct, precision)}
        for precision in ("fp16", "bf16")
    }
    dense = timings["fp16"].get("dense_fa2")
    speedup = dense / timings["fp16"][path] if dense is not None else None
    return dict(
        latency_ms=timings, primary_path=path, dense_speedup=speedup,
        kernel_efficiency_factor=None if speedup is None else speedup * (100 - sparsity_pct) / 100,
    )


def _load_comfyui_node_mappings():
    """The nodes of the checkout or installed package, else the copy bundled in a wheel."""
    try:
        from comfyui_nodes.blocksparse_attn3d_nodes import NODE_CLASS_MAPPINGS
    except ModuleNotFoundError:
        from blocksparse_attn3d._comfyui_nodes.blocksparse_attn3d_nodes import (
            NODE_CLASS_MAPPINGS,
        )
    return NODE_CLASS_MAPPINGS


def _smoke(x):
    from copy import copy
    from types import SimpleNamespace

    from blocksparse_attn3d.diffusers_processor import patch_video_dit_attention

    nodes = _load_comfyui_node_mappings()

    def identity(value):
        return value

    layer = SimpleNamespace(num_heads=1, processor=None, to_q=identity, to_k=identity,
                            to_v=identity, to_out=(identity, identity))
    layer.set_processor = lambda processor: setattr(layer, "processor", processor)
    model = SimpleNamespace(named_modules=lambda: iter([("self_attn", layer)]))
    cfg, = nodes["IxiBlockSparse3DMaskConfig"]().build_config(sparsity_target=0.5)
    patch_video_dit_attention(model, cfg)
    expected = sdpa.block_sparse_sdpa(x, x, x, routing=cfg.routing, sparsity_target=0.5)
    original = SimpleNamespace(model_options={})
    original.clone = lambda: copy(original)
    patched, = nodes["IxiBlockSparse3DAttentionPatcher"]().patch_model(original, cfg)
    hook = patched.model_options["transformer_options"]["patches_replace"]["attn1"][("input", 0)]
    return {"diffusers": np.array_equal(layer.processor(layer, x), expected),
            "comfyui": np.array_equal(hook(x, x, x, {"n_heads": 1}), expected)}


def _package_checks(attention):
    attention = sdpa.block_sparse_sdpa if attention is None else attention
    rng = np.random.default_rng(12)
    q, k, v = (rng.uniform(-0.5, 0.5, (1, 128, 8)).astype("f") for _ in range(3))
    mask = np.array([[True, False], [True, False]])
    checks, metrics = {}, {}
    for precision, storage, tolerance in (
        (sdpa.AttentionPrecision.EXACT_FP16, sdpa.Precision.FP16, 5e-4),
        (sdpa.AttentionPrecision.EXACT_BF16, sdpa.Precision.BF16, 2e-3),
    ):
        a, b, c = (sdpa.STORAGE_ROUNDING[storage](x) for x in (q, k, v))
        logits = a @ b.swapaxes(-1, -2) * q.shape[-1] ** -0.5
        logits[..., 64:] = -np.inf
        expected = sdpa.stable_softmax(logits) @ c
        actual = attention(q, k, v, mask=mask, precision=precision)
        linf = cosine = None
        if actual.shape == expected.shape and np.isfinite(actual).all():
            a, b = (x.astype("d").ravel() for x in (actual, expected))
            linf = float(np.max(abs(a - b)))
            cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) if a.any() else 0.0
        metrics[precision] = dict(linf=linf, cos_sim=cosine)
        checks[precision] = linf is not None and linf <= tolerance and cosine >= 0.999995
        bad_k, bad_v = k.copy(), v.copy()
        bad_k[:, 64:] = bad_v[:, 64:] = np.nan
        dirty = attention(q, bad_k, bad_v, mask=mask, precision=precision)
        checks[f"{precision}_masked_nan"] = (
            dirty.shape == actual.shape and dirty.dtype == actual.dtype
            and np.isfinite(dirty).all() and dirty.tobytes() == actual.tobytes()
        )
    checks.update(_smoke(q))
    return checks, metrics
