from copy import copy
from dataclasses import replace
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from blocksparse_attn3d import MaskFamily, block_sparse_sdpa, build_block_csr_mask
from blocksparse_attn3d.diffusers_processor import (
    AttentionPatchConfig,
    CrossAttentionPolicy,
    IxiBlockSparse3DAttnProcessor,
    PatchScope,
    patch_video_dit_attention,
    unpatch_video_dit_attention,
    validate_patch_config,
)
from blocksparse_attn3d.sdpa import RoutingMode


ROOT = Path(__file__).resolve().parents[1]


def identity(x):
    return x


class Attention:
    num_heads = 2
    to_q = staticmethod(identity)
    to_k = staticmethod(identity)
    to_v = staticmethod(identity)
    to_out = (identity, identity)

    def __init__(self, cross=None):
        self.is_cross_attention = cross
        self.processor = object()

    def set_processor(self, processor):
        self.processor = processor


class DiT:
    def __init__(self):
        self.modules = {"a": Attention(), "b": Attention(), "c": Attention(cross=True)}

    def named_modules(self):
        return iter(self.modules.items())


def tokens(n):
    return np.random.default_rng(n).normal(size=(2, n, 8)).astype(np.float32)


def heads(x):
    return x.reshape(2, -1, 2, 4).transpose(0, 2, 1, 3)


def channels(x):
    return x.transpose(0, 2, 1, 3).reshape(2, -1, 8)


@pytest.mark.parametrize("routing", list(RoutingMode))
def test_sparse_attention_and_double_patch(routing, tmp_path):
    model = DiT()
    originals = {name: layer.processor for name, layer in model.named_modules()}
    cfg = AttentionPatchConfig(routing=routing, grid=(2, 8, 8), sparsity_target=0.5)
    first = patch_video_dit_attention(model, cfg)
    second = patch_video_dit_attention(model, cfg)
    assert len(first.entries) == len(second.entries) == 2
    x = tokens(128)
    q = heads(x)
    if routing is RoutingMode.STATIC_CSR:
        mask = build_block_csr_mask(MaskFamily.STA, cfg.grid, cfg.block_shape, Fraction(1, 2))
        expected = block_sparse_sdpa(q, q, q, indptr=mask.indptr, indices=mask.indices)
    else:
        expected = block_sparse_sdpa(q, q, q, routing=routing, sparsity_target=0.5)
    outputs = {name: model.modules[name].processor(model.modules[name], x) for name in ("a", "b")}
    assert model.modules["c"].processor is originals["c"]
    assert unpatch_video_dit_attention(model, second) == 2
    assert all(layer.processor is originals[name] for name, layer in model.named_modules())
    output_path = tmp_path / "video_attention.npz"
    np.savez(output_path, **outputs)
    dense_scores = q @ q.swapaxes(-1, -2) * 0.5
    weights = np.exp(dense_scores - dense_scores.max(axis=-1, keepdims=True))
    dense = channels((weights / weights.sum(axis=-1, keepdims=True)) @ q)
    with np.load(output_path, allow_pickle=False) as saved:
        assert set(saved.files) == {"a", "b"}
        for name in saved.files:
            np.testing.assert_array_equal(saved[name], channels(expected))
            assert not np.allclose(saved[name], dense)


def test_dense_cross_attention_and_mask_rejection():
    model = DiT()
    cfg = AttentionPatchConfig(scope=PatchScope.ALL_ATTENTION)
    patch_video_dit_attention(model, cfg)
    layer = model.modules["c"]
    x, context = tokens(3), tokens(5)
    logits = heads(x) @ heads(context).swapaxes(-1, -2) * 0.5
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    expected = channels((weights / weights.sum(axis=-1, keepdims=True)) @ heads(context))
    np.testing.assert_array_equal(layer.processor(layer, x, context), expected)
    for encoder in (None, context):
        with pytest.raises(ValueError, match="attention_mask"):
            layer.processor(layer, x, encoder, attention_mask=np.zeros((3, 5)))
    reject = IxiBlockSparse3DAttnProcessor(replace(
        cfg, cross_attention_policy=CrossAttentionPolicy.REJECT_CROSS_ATTENTION,
    ))
    with pytest.raises(ValueError, match="cross-attention"):
        reject(layer, x, context)


@pytest.mark.parametrize("changes", [
    {"block_shape": (2, 8, 8)}, {"grid": (0, 8, 8)}, {"sparsity_target": float("nan")},
    {"routing": RoutingMode.STATIC_CSR}, {"scope": "typo"},
])
def test_invalid_config(changes):
    with pytest.raises(ValueError):
        validate_patch_config(replace(AttentionPatchConfig(), **changes))


class Patcher:
    def __init__(self):
        self.marker = object()
        self.model_options = {"transformer_options": {
            "control": self.marker,
            "patches_replace": {"attn1": {("output", 1): self.marker}, "attn2": self.marker},
        }}

    def clone(self):
        return copy(self)


class PatcherWithRegistration(Patcher):
    def set_model_attn1_replace(self, fn, *key):
        self.model_options["transformer_options"]["patches_replace"]["attn1"][key] = fn


@pytest.mark.parametrize("patcher_cls", [Patcher, PatcherWithRegistration])
def test_path_loaded_comfy_nodes(patcher_cls):
    spec = spec_from_file_location(
        "standalone_nodes", ROOT / "comfyui_nodes" / "blocksparse_attn3d_nodes.py",
    )
    nodes = module_from_spec(spec)
    spec.loader.exec_module(nodes)
    classes = nodes.NODE_CLASS_MAPPINGS
    assert set(classes) == set(nodes.NODE_DISPLAY_NAME_MAPPINGS)
    for cls in classes.values():
        assert cls.INPUT_TYPES()["required"]
        assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES) == 1
        assert callable(getattr(cls, cls.FUNCTION))
        assert cls.CATEGORY == "Ixapta/Attention"
    (cfg,) = classes["IxiBlockSparse3DMaskConfig"]().build_config(sparsity_target=0.5)
    patcher = classes["IxiBlockSparse3DAttentionPatcher"]()
    original = patcher_cls()
    (patched,) = patcher.patch_model(original, cfg)
    assert patched is not original
    before, after = [m.model_options["transformer_options"] for m in (original, patched)]
    assert before["control"] is after["control"] is original.marker
    assert before["patches_replace"]["attn2"] is after["patches_replace"]["attn2"]
    assert before["patches_replace"]["attn1"] == {("output", 1): original.marker}
    assert after["patches_replace"]["attn1"][("output", 1)] is original.marker
    hook = after["patches_replace"]["attn1"][("input", 0)]
    x = tokens(128)
    q = heads(x)
    expected = block_sparse_sdpa(q, q, q, routing=cfg.routing, sparsity_target=0.5)
    np.testing.assert_array_equal(hook(x, x, x, {"n_heads": 2}), channels(expected))
    raw = DiT()
    assert patcher.patch_model(raw, cfg) == (raw,)
    assert isinstance(raw.modules["a"].processor, IxiBlockSparse3DAttnProcessor)


def test_import_without_optional_frameworks():
    code = (
        "import sys; import blocksparse_attn3d; "
        "print(any(name in sys.modules for name in ('torch', 'diffusers', 'comfy')))"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=ROOT / "src",
        capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "False"
