"""ComfyUI custom nodes for 3D block-sparse attention."""

from math import prod

from blocksparse_attn3d.cuda_build import load_v4_cuda_library
from blocksparse_attn3d.diffusers_processor import (
    AttentionPatchConfig,
    IxiBlockSparse3DAttnProcessor,
    merge_heads,
    patch_video_dit_attention,
    split_heads,
    validate_patch_config,
)
from blocksparse_attn3d.masks import MaskFamily
from blocksparse_attn3d.sdpa import AttentionPrecision, ExecutionBackend, RoutingMode


class IxiBlockSparse3DMaskConfig:
    RETURN_TYPES = ("BSA3D_CONFIG",)
    RETURN_NAMES = ("bsa_config",)
    FUNCTION = "build_config"
    CATEGORY = "Ixapta/Attention"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask_family": ([item.value for item in MaskFamily],),
                "routing": ([item.value for item in RoutingMode],
                            {"default": RoutingMode.ONLINE_TILE_POOLED.value}),
                "sparsity_target": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 0.99}),
            },
            "optional": {
                "grid_t": ("INT", {"default": 0, "min": 0}),
                "grid_h": ("INT", {"default": 0, "min": 0}),
                "grid_w": ("INT", {"default": 0, "min": 0}),
                "block_t": ("INT", {"default": 1, "min": 1}),
                "block_h": ("INT", {"default": 8, "min": 1}),
                "block_w": ("INT", {"default": 8, "min": 1}),
                "precision": ([item.value for item in AttentionPrecision
                               if item is not AttentionPrecision.FP8_QK_OPT_IN],),
                "backend": ([item.value for item in ExecutionBackend],),
            },
        }

    def build_config(
        self, mask_family=MaskFamily.STA, routing=RoutingMode.ONLINE_TILE_POOLED,
        sparsity_target=0.8, grid_t=0, grid_h=0, grid_w=0, block_t=1, block_h=8, block_w=8,
        precision=AttentionPrecision.EXACT_FP16, backend=ExecutionBackend.AUTO,
    ):
        grid = (grid_t, grid_h, grid_w)
        config = AttentionPatchConfig(
            mask_family=MaskFamily(mask_family), routing=RoutingMode(routing),
            sparsity_target=sparsity_target, grid=grid if any(grid) else None,
            block_shape=(block_t, block_h, block_w),
            precision=AttentionPrecision(precision), backend=ExecutionBackend(backend),
        )
        validate_patch_config(config)
        return (config,)


def _take(tensor):
    """The tensor of a single-owner attention container, which this consumes, else the tensor.

    Tensors and arrays have a take(index) of their own; a container has no shape.
    """
    take = getattr(tensor, "take", None)
    return take() if callable(take) and not hasattr(tensor, "shape") else tensor


class _OptimizedAttentionOverride:
    """ComfyUI's optimized_attention_override hook, called as (original_func, *args, **kwargs).

    Long unmasked self-attention goes to the block-sparse processor; every other call goes,
    unchanged, to the override that was installed before this one, else to original_func.
    """

    def __init__(self, processor, min_seq_len, prior_override):
        self.processor = processor
        self.min_seq_len = min_seq_len
        self.prior_override = prior_override
        self.calls_accelerated = 0
        self.calls_delegated = 0

    def stats(self) -> dict[str, int]:
        return {"calls_accelerated": self.calls_accelerated,
                "calls_delegated": self.calls_delegated}

    def _qualify(self, args, kwargs):
        """q, k and v as (B, H, N, D) if the processor is to attend to them, else None."""
        if not 3 <= len(args) <= 5:  # (q, k, v[, heads[, mask]]); the rest are keywords
            return None
        heads = args[3] if len(args) > 3 else kwargs.get("heads")
        mask = args[4] if len(args) > 4 else kwargs.get("mask")
        precision = kwargs.get("attn_precision")
        if mask is not None or bool(kwargs.get("enable_gqa")):
            return None
        if precision is not None and str(precision).endswith("float32"):
            return None
        if not isinstance(heads, int) or heads <= 0:
            return None
        qkv = args[:3]
        shape = tuple(getattr(qkv[0], "shape", ()))
        if any(tuple(getattr(x, "shape", ())) != shape for x in qkv[1:]):
            return None  # cross-attention
        if bool(kwargs.get("skip_reshape")):
            if len(shape) != 4:
                return None
        elif len(shape) != 3 or shape[2] % heads:
            return None
        else:
            qkv = [split_heads(x, heads) for x in qkv]
        config, q = self.processor.config, qkv[0]
        tokens, head_dim = q.shape[-2:]
        if tokens < self.min_seq_len:
            return None
        if config.grid is not None and tokens != prod(config.grid):
            return None
        if "cuda" in str(getattr(q, "device", "")):  # never copied to the host for NumPy
            if head_dim != 128 or not str(q.dtype).endswith(("float16", "bfloat16")):
                return None
            if config.precision is AttentionPrecision.EXACT_FP32:
                return None
            if config.backend is ExecutionBackend.AUTO and load_v4_cuda_library().handle is None:
                return None
        return qkv

    def __call__(self, original_func, *args, **kwargs):
        if len(args) >= 3:
            args = (*map(_take, args[:3]), *args[3:])
        qkv = self._qualify(args, kwargs)
        if qkv is None:
            self.calls_delegated += 1
            if self.prior_override is None:
                return original_func(*args, **kwargs)
            return self.prior_override(original_func, *args, **kwargs)
        out = self.processor.attend(*qkv, scale=kwargs.get("scale"))
        self.calls_accelerated += 1
        return out if bool(kwargs.get("skip_output_reshape")) else merge_heads(out)


class IxiBlockSparse3DAttentionPatcher:
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("patched_model",)
    FUNCTION = "patch_model"
    CATEGORY = "Ixapta/Attention"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL",), "bsa_config": ("BSA3D_CONFIG",)},
            "optional": {
                "block_name": (["input", "middle", "output", "double_block", "single_block"],),
                "block_number": ("INT", {"default": 0, "min": 0}),
                "transformer_index": ("INT", {"default": -1, "min": -1}),
                "min_seq_len": ("INT", {"default": 256, "min": 64}),
            },
        }

    def patch_model(
        self, model, bsa_config, block_name="input", block_number=0, transformer_index=-1,
        min_seq_len=256,
    ):
        if not callable(getattr(model, "clone", None)) or not hasattr(model, "model_options"):
            patch_video_dit_attention(model, bsa_config)
            return (model,)

        processor = IxiBlockSparse3DAttnProcessor(bsa_config)

        def replacement(q, k, v, extra_options, mask=None):
            if mask is not None or extra_options.get("attention_mask") is not None:
                raise ValueError("attention_mask is unsupported")
            if len(q.shape) == 4:
                return processor.attend(q, k, v)
            heads = extra_options["n_heads"]
            return merge_heads(processor.attend(*(split_heads(x, heads) for x in (q, k, v))))

        patched = model.clone()
        if patched is model:
            raise ValueError("clone() must return a distinct model patcher")
        patched.model_options = dict(patched.model_options)
        options = dict(patched.model_options.get("transformer_options", {}))
        patches = dict(options.get("patches_replace", {}))
        attn1 = dict(patches.get("attn1", {}))
        patches["attn1"] = attn1
        options["patches_replace"] = patches
        patched.model_options["transformer_options"] = options
        register = getattr(patched, "set_model_attn1_replace", None)
        key = (block_name, block_number)
        if transformer_index >= 0:
            key += (transformer_index,)
        if callable(register):
            register(replacement, *key)
        else:
            attn1[key] = replacement
        # ComfyUI may replace transformer_options with a copy during registration.
        live_options = patched.model_options.get("transformer_options")
        if live_options is None:
            live_options = {}
            patched.model_options["transformer_options"] = live_options
        # DiTs skip patches_replace and call optimized_attention, which consults this hook.
        live_options["optimized_attention_override"] = _OptimizedAttentionOverride(
            processor, min_seq_len, live_options.get("optimized_attention_override"),
        )
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "IxiBlockSparse3DMaskConfig": IxiBlockSparse3DMaskConfig,
    "IxiBlockSparse3DAttentionPatcher": IxiBlockSparse3DAttentionPatcher,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "IxiBlockSparse3DMaskConfig": "Ixapta 3D Block-Sparse Mask Config",
    "IxiBlockSparse3DAttentionPatcher": "Ixapta 3D Block-Sparse Attention Patcher",
}
