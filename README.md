<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ixapta-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/ixapta-logo-light.svg">
    <img alt="Ixapta" src="assets/ixapta-logo-light.svg" width="96">
  </picture>
</p>

# blocksparse-attn3d — Exact 3D block-sparse video attention

Part of the [Ixapta](https://github.com/Ixapta/blocksparse-attn3d) video acceleration suite.

The package computes attention over selected 64-token blocks with a NumPy reference
and native CUDA kernels for sm_86 (Ampere) and sm_89 (Ada). Set the mask to match
the token order of your video grid. Exact attention is evaluated over the retained
keys and values.

## PyTorch

From the source checkout, install the package with `pip install -e .`.
With PyTorch installed, run:

```python
import torch
from blocksparse_attn3d import ExecutionBackend, block_sparse_sdpa

q, k, v = (torch.randn(1, 2, 128, 128, dtype=torch.float16) for _ in range(3))
out = block_sparse_sdpa(q, k, v, mask=[[True, False], [True, True]])
```

## HuggingFace diffusers

Pass your loaded video transformer's attention modules to the patcher.
The default scope installs `IxiBlockSparse3DAttnProcessor` on self-attention.

```python
from blocksparse_attn3d.diffusers_processor import (
    AttentionPatchConfig, patch_video_dit_attention, unpatch_video_dit_attention,
)

patch = patch_video_dit_attention(pipe.transformer, AttentionPatchConfig(sparsity_target=0.8))
# Run inference with pipe here.
unpatch_video_dit_attention(pipe.transformer, patch)
```

## ComfyUI custom nodes

For all-in-one ComfyUI installation across the Ixapta video suite, use
[ComfyUI-Ixapta](https://github.com/Ixapta/ComfyUI-Ixapta).

To install standalone, install the package in ComfyUI's Python environment, copy
`comfyui_nodes/blocksparse_attn3d_nodes.py` into `custom_nodes`, and restart ComfyUI.
The module exports `NODE_CLASS_MAPPINGS`. Connect the configuration output of
`IxiBlockSparse3DMaskConfig` to `IxiBlockSparse3DAttentionPatcher` and connect
your model to the patcher. Feed the patched model to the sampler.

## Dual-arch CUDA build

```sh
cmake -S native -B build -DCMAKE_CUDA_ARCHITECTURES='86;89'
cmake --build build
export BSA3D_V4_LIBRARY=build/libbsa3d_v4.so
```

Move the tensors from the PyTorch example to CUDA and select the backend for
your device to require native execution.

```python
q, k, v = (tensor.cuda() for tensor in (q, k, v))
backend = {
    (8, 6): ExecutionBackend.CUDA_V4_SM86_FAST,
    (8, 9): ExecutionBackend.CUDA_V4_SM89,
}[torch.cuda.get_device_capability(q.device)]
out = block_sparse_sdpa(q, k, v, mask=[[True, False], [True, True]], backend=backend)
```

## Reproduction and regression

Run from the source checkout:

```sh
python -m benchmarks.repro_vs_fa2_flex --out repro.json
python -m benchmarks.verify_package_regression --out regression.json
```

Without `--out`, both commands create a unique report in the temporary directory
and print its path. The regression gate exits 0 when every executed check passes
and 2 on failure. CPU coverage includes exact FP16 and BF16, masked-block NaN
invariance, and adapter calls with lightweight model stand-ins.

Provide `--device-samples samples.json` to require a performance comparison.
The file must contain a nonempty JSON array of records with `arch`, `profile`,
`sparsity_pct`, `precision`, `path`, and `latency_ms`. Invalid records,
missing references, and regressions above 5% fail the gate.

Dense speedup is Sparsity Factor × Kernel Efficiency Factor. For sparsity fraction
`s`, the first term is `1 / (1 - s)`. The second is active TFLOP/s divided by
dense FA2 TFLOP/s. Offline timing status is `DEVICE_NOT_EXECUTED`.
The report leaves per-case efficiency and speedup null where reference timings
are unavailable.

Use `--mode cuda_live` on a matching CUDA device with the native library loaded
and a PyTorch installation with flash attention and compiled FlexAttention support.
Live mode measures a synthetic single-head FP16 workload padded to 64 tokens.
It reports the actual retained fraction used for the live decomposition. The
benchmark exits 0 for a completed plan or timing run and 2 when live timing
cannot complete.

## Recorded GPU benchmarks

FP16 latency in milliseconds on L4 (sm_89) and RTX 3090 (sm_86). Path A uses
the faster CTA configuration on L4 and `PathA_f16pv_fast` on RTX 3090. B1 and
B2 include preprocessing. The final column uses Path A and rounded factors.

| Device | Workload | Sparsity | Dense FA2 | Flex exact64 | SageAttention 1.0.6 | Path A | B1 | B2 | Sparsity × efficiency = dense speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L4 | Medium 16k | 70% | 53.031 | 41.734 | 44.294 | 17.963 | 15.318 | 13.157 | 3.33 × 0.886 = 2.95 |
| L4 | Medium 16k | 80% | 53.031 | 30.739 | 44.294 | 12.54 | 10.835 | 9.504 | 5.00 × 0.846 = 4.23 |
| L4 | Medium 16k | 90% | 53.031 | 18.45 | 44.294 | 6.782 | 6.563 | 6.275 | 10.00 × 0.782 = 7.82 |
| L4 | 480p | 70% | 359.074 | 287.709 | 293.748 | 119.481 | 96.715 | 75.852 | 3.33 × 0.902 = 3.01 |
| L4 | 480p | 80% | 359.074 | 221.032 | 293.748 | 81.221 | 67.106 | 54.031 | 5.00 × 0.884 = 4.42 |
| L4 | 480p | 90% | 359.074 | 131.307 | 293.748 | 41.604 | 36.689 | 31.697 | 10.00 × 0.863 = 8.63 |
| L4 | 720p | 70% | 1960.37 | 1301.508 | 1538.814 | 636.569 | 502.556 | 378.679 | 3.33 × 0.924 = 3.08 |
| L4 | 720p | 80% | 1960.37 | 922.016 | 1538.814 | 427.478 | 337.948 | 259.827 | 5.00 × 0.917 = 4.59 |
| L4 | 720p | 90% | 1960.37 | 514.48 | 1538.814 | 216.222 | 178.528 | 141.336 | 10.00 × 0.907 = 9.07 |
| RTX 3090 | 480p | 70% | 298.302 | 197.042 | — | 74.058 | — | — | 3.33 × 1.208 = 4.03 |
| RTX 3090 | 480p | 80% | 298.302 | 147.865 | — | 49.055 | — | — | 5.00 × 1.216 = 6.08 |
| RTX 3090 | 480p | 90% | 298.302 | 86.199 | — | 24.652 | — | — | 10.00 × 1.210 = 12.10 |
| RTX 3090 | 720p | 70% | 1642.031 | 946.923 | — | 424.499 | — | — | 3.33 × 1.160 = 3.87 |
| RTX 3090 | 720p | 80% | 1642.031 | 649.754 | — | 279.898 | — | — | 5.00 × 1.173 = 5.87 |
| RTX 3090 | 720p | 90% | 1642.031 | 365.771 | — | 137.175 | — | — | 10.00 × 1.197 = 11.97 |

The L4 run passed 4/4 compute-sanitizer checks. The RTX 3090 run reported
zero spills and a −1.88 GB peak VRAM delta at 720p FP16. Across both
precisions and video workloads on RTX 3090, Path A reached
3.84×–12.10× vs dense FA2 and 2.20×–3.50× vs FlexAttention exact64.

Use `A`, `B1`, or `B2` as the L4 sample path and
`PathA_f16pv_fast` for RTX 3090. Samples should match the archived workload,
precision, and timing scope. Historical runs used 24 heads for Medium 16k
and 40 heads for the video profiles. The live CLI uses one head.

## Honest caveats

- Visual quality on real video diffusion checkpoints remains pending for v1.0,
  including PSNR, LPIPS, VBench and FVD.
- Path B1 FP8 QK is opt-in and scoped to sm_89 and later.
- The SageAttention2++ comparator is pending.
- The native fast path is scoped to `HEAD_DIM=128`.
