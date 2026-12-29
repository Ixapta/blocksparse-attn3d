"""Regression tests for ComfyUI2 replacing transformer_options during registration."""

from copy import copy
from unittest.mock import Mock

import numpy as np

from comfyui_nodes.blocksparse_attn3d_nodes import (
    IxiBlockSparse3DAttentionPatcher,
    IxiBlockSparse3DMaskConfig,
)
from blocksparse_attn3d import block_sparse_sdpa
from blocksparse_attn3d.diffusers_processor import merge_heads


class CopyingComfyModelPatcher:
    def __init__(self, **transformer_options):
        self.model_options = {"transformer_options": transformer_options}

    def clone(self):
        cloned = copy(self)
        cloned.model_options = self.model_options.copy()
        return cloned

    def set_model_attn1_replace(self, patch, *key):
        self.options_before_registration = self.model_options["transformer_options"]
        self.model_options["transformer_options"] = self.model_options["transformer_options"].copy()
        options = self.model_options["transformer_options"]
        patches = options.get("patches_replace", {}).copy()
        attn1 = patches.get("attn1", {}).copy()
        options["patches_replace"] = patches
        patches["attn1"] = attn1
        attn1[key] = patch


def test_live_override_accelerates_both_self_attention_layouts():
    model = CopyingComfyModelPatcher()
    (cfg,) = IxiBlockSparse3DMaskConfig().build_config()
    (patched,) = IxiBlockSparse3DAttentionPatcher().patch_model(
        model, cfg, block_name="double_block", block_number=0,
    )

    options = patched.model_options["transformer_options"]
    assert "optimized_attention_override" in options
    assert options is not patched.options_before_registration
    assert "optimized_attention_override" not in patched.options_before_registration
    attn1 = options["patches_replace"]["attn1"]
    assert ("double_block", 0) in attn1
    assert patched.model_options is not model.model_options
    assert model.model_options == {"transformer_options": {}}

    override = options["optimized_attention_override"]
    dense = Mock()
    qkv = tuple(np.random.default_rng(4).normal(size=(3, 1, 2, 256, 8)).astype(np.float32))
    flat = tuple(merge_heads(x) for x in qkv)
    expected = merge_heads(block_sparse_sdpa(
        *qkv, routing=cfg.routing, sparsity_target=cfg.sparsity_target,
    ))
    # MiniMax H3 supplies split heads and MOSS-Image supplies (1, 256, 16).
    for inputs, skip_reshape in ((qkv, True), (flat, False)):
        output = override(dense, *inputs, 2, skip_reshape=skip_reshape)
        np.testing.assert_array_equal(output, expected)
    assert override.calls_accelerated >= 2
    assert override.calls_delegated == 0
    dense.assert_not_called()
    legacy = attn1[("double_block", 0)](*flat, {"n_heads": 2})
    np.testing.assert_array_equal(legacy, expected)


def test_live_override_delegates_short_sequences_to_prior():
    prior = Mock()
    model = CopyingComfyModelPatcher(optimized_attention_override=prior)
    (cfg,) = IxiBlockSparse3DMaskConfig().build_config()
    (patched,) = IxiBlockSparse3DAttentionPatcher().patch_model(
        model, cfg, block_name="double_block", block_number=0,
    )

    override = patched.model_options["transformer_options"]["optimized_attention_override"]
    assert override.prior_override is prior
    dense = Mock()
    short = tuple(np.zeros((1, 2, 64, 8), dtype=np.float32) for _ in range(3))
    result = override(dense, *short, 2, skip_reshape=True)
    assert result is prior.return_value
    prior.assert_called_once_with(dense, *short, 2, skip_reshape=True)
    dense.assert_not_called()
    assert override.calls_delegated == 1
    assert override.calls_accelerated == 0
    original = model.model_options["transformer_options"]
    assert original["optimized_attention_override"] is prior
    assert "patches_replace" not in original
