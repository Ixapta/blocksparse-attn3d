"""ComfyUI's optimized_attention_override hook, the bundled v4 library and the wheel layout."""

import json
import os
import subprocess
import sys
from copy import copy
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np
import pytest

import comfyui_nodes
import setup
from comfyui_nodes import blocksparse_attn3d_nodes as nodes
from blocksparse_attn3d import block_sparse_sdpa, cuda_build
from blocksparse_attn3d.diffusers_processor import merge_heads

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "blocksparse_attn3d"
(CONFIG,) = nodes.IxiBlockSparse3DMaskConfig().build_config(sparsity_target=0.5)
QKV = tuple(np.random.default_rng(3).normal(size=(3, 1, 2, 256, 8)).astype(np.float32))
FLAT = tuple(merge_heads(x) for x in QKV)  # (1, 256, 16)
SHORT = tuple(x[:, :, :64] for x in QKV)
SPARSE = block_sparse_sdpa(*QKV, routing=CONFIG.routing, sparsity_target=0.5)
FLAT_SPARSE = merge_heads(SPARSE)
MASK = np.ones((256, 256), bool)
WRAPPED = {"transformer_options": {"block_index": 0}, "_inside_attn_wrapper": True}


class Patcher:
    def __init__(self, **transformer_options):
        self.model_options = {"transformer_options": transformer_options}

    def clone(self):
        return copy(self)


class Dense:
    """Stands in for the attention function that ComfyUI wraps."""

    def __init__(self):
        self.calls, self.result = [], object()

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


class Container:
    """Like ComfyUI's AttentionTensorContainer: take() hands the tensor over once."""

    def __init__(self, tensor):
        self.tensor = tensor

    def take(self):
        tensor, self.tensor = self.tensor, None
        assert tensor is not None, "consumed twice"
        return tensor


def _override(model):
    (patched,) = nodes.IxiBlockSparse3DAttentionPatcher().patch_model(model, CONFIG)
    return patched.model_options["transformer_options"]["optimized_attention_override"]


def test_patching_leaves_the_original_model_alone():
    original = Patcher(control="kept")
    (patched,) = nodes.IxiBlockSparse3DAttentionPatcher().patch_model(original, CONFIG)
    options = patched.model_options["transformer_options"]
    assert patched is not original
    assert original.model_options == {"transformer_options": {"control": "kept"}}
    assert options["control"] == "kept" and ("input", 0) in options["patches_replace"]["attn1"]
    override = options["optimized_attention_override"]
    assert (override.min_seq_len, override.prior_override) == (256, None)
    assert override.stats() == {"calls_accelerated": 0, "calls_delegated": 0}
    optional = nodes.IxiBlockSparse3DAttentionPatcher.INPUT_TYPES()["optional"]
    assert optional["min_seq_len"] == ("INT", {"default": 256, "min": 64})


def test_long_self_attention_is_sparse_in_every_layout():
    override, dense = _override(Patcher()), Dense()
    # The arrays, like tensors, have a take(index) of their own and are not containers.
    calls = [  # arguments, keywords, expected
        ((*QKV, 2), {"skip_reshape": True}, FLAT_SPARSE),  # (B, H, N, D) to (B, N, C)
        ((*FLAT, 2), {}, FLAT_SPARSE),  # (B, N, C) to (B, N, C)
        ((*QKV, 2), {"skip_reshape": True, "skip_output_reshape": True}, SPARSE),  # 4D to 4D
        ((*map(Container, QKV), 2), {"skip_reshape": True}, FLAT_SPARSE),
        (FLAT, {"heads": 2}, FLAT_SPARSE),
    ]
    for count, (args, kwargs, expected) in enumerate(calls, 1):
        out = override(dense, *args, **kwargs, **WRAPPED)
        assert out.shape == expected.shape and out.dtype == np.float32
        np.testing.assert_array_equal(out, expected)
        assert override.calls_accelerated == count
    assert not dense.calls and override.calls_delegated == 0
    dense_scores = QKV[0] @ QKV[1].swapaxes(-1, -2) * 8**-0.5
    weights = np.exp(dense_scores - dense_scores.max(-1, keepdims=True))
    assert not np.allclose(SPARSE, weights / weights.sum(-1, keepdims=True) @ QKV[2])
    scaled = override(dense, *QKV, 2, skip_reshape=True, skip_output_reshape=True, scale=0.1)
    np.testing.assert_array_equal(scaled, block_sparse_sdpa(
        *QKV, routing=CONFIG.routing, sparsity_target=0.5, scale=0.1))


@pytest.mark.parametrize(("args", "kwargs"), [
    ((QKV[0], *SHORT[1:], 2), {"skip_reshape": True}),
    ((*QKV, 2), {"skip_reshape": True, "mask": MASK}),
    ((*QKV, 2, MASK), {"skip_reshape": True}),
    ((*SHORT, 2), {"skip_reshape": True}),
    ((*QKV, 2), {"skip_reshape": True, "attn_precision": "torch.float32"}),
    ((*QKV, 2), {"skip_reshape": True, "enable_gqa": True}),
    (QKV, {"skip_reshape": True}),
    ((*QKV, 0), {"skip_reshape": True}),
    ((*QKV, 2), {}),
    ((*FLAT, 3), {}),
    ((*FLAT, 2), {"skip_reshape": True}),
], ids=["cross", "mask", "positional-mask", "short", "fp32", "gqa", "no-heads", "zero-heads",
        "4d-unsplit", "indivisible", "3d-split"])
def test_other_calls_are_delegated_unchanged(args, kwargs):
    override, dense = _override(Patcher()), Dense()
    kwargs = kwargs | WRAPPED
    assert override(dense, *args, **kwargs) is dense.result
    ((got_args, got_kwargs),) = dense.calls
    assert len(got_args) == len(args) and all(a is b for a, b in zip(got_args, args))
    assert got_kwargs.keys() == kwargs.keys()
    assert all(got_kwargs[name] is kwargs[name] for name in kwargs)
    assert override.stats() == {"calls_accelerated": 0, "calls_delegated": 1}


def test_delegated_containers_arrive_unwrapped():
    override, dense = _override(Patcher()), Dense()
    assert override(dense, *map(Container, SHORT), 2, skip_reshape=True) is dense.result
    ((args, _),) = dense.calls
    assert all(a is b for a, b in zip(args, (*SHORT, 2)))


def test_cuda_needs_the_native_library(monkeypatch, tmp_path):
    monkeypatch.setenv("BSA3D_V4_LIBRARY", str(tmp_path / "absent.so"))

    def cuda(dim=128, dtype="torch.float16"):  # no data: a host copy raises AttributeError
        return [SimpleNamespace(shape=(1, 2, 256, dim), device="cuda:0", dtype=dtype)] * 3

    override, dense = _override(Patcher()), Dense()
    layout = {"skip_reshape": True, "skip_output_reshape": True}
    assert override(dense, *cuda(), 2, **layout) is dense.result
    assert override.stats() == {"calls_accelerated": 0, "calls_delegated": 1}
    ready = cuda_build.V4Library(cuda_build.CudaStatus.DEVICE_READY, "", object())
    monkeypatch.setattr(nodes, "load_v4_cuda_library", lambda: ready)
    monkeypatch.setattr(override.processor, "attend", lambda q, k, v, scale: (q, scale))
    q = cuda(dtype="torch.bfloat16")[0]
    assert override(dense, q, q, q, 2, scale=0.5, **layout) == (q, 0.5)
    for unfit in (cuda(dim=64), cuda(dtype="torch.float32")):
        assert override(dense, *unfit, 2, **layout) is dense.result
    assert override.stats() == {"calls_accelerated": 1, "calls_delegated": 3}


def test_prior_overrides_stay_in_the_chain():
    seen = []

    def prior(func, *args, **kwargs):
        seen.append(len(args))
        return func(*args, **kwargs)

    model = Patcher(optimized_attention_override=prior)
    (once,) = nodes.IxiBlockSparse3DAttentionPatcher().patch_model(model, CONFIG)
    inner = once.model_options["transformer_options"]["optimized_attention_override"]
    outer, dense = _override(once), Dense()  # the node applied twice
    assert model.model_options["transformer_options"]["optimized_attention_override"] is prior
    assert inner.prior_override is prior and outer.prior_override is inner
    assert outer(dense, *SHORT, 2, skip_reshape=True) is dense.result
    assert seen == [4] and len(dense.calls) == 1
    assert outer.stats() == inner.stats() == {"calls_accelerated": 0, "calls_delegated": 1}
    outer(dense, *QKV, 2, skip_reshape=True)
    assert seen == [4] and len(dense.calls) == 1
    assert (outer.calls_accelerated, inner.calls_accelerated) == (1, 0)


def test_library_precedence_and_missing_files(monkeypatch, tmp_path):
    bundled = Path(cuda_build.__file__).resolve().parent / "_native" / "libbsa3d_v4.so"
    explicit, named = (tmp_path.resolve() / name for name in ("explicit.so", "named.so"))
    monkeypatch.setenv("BSA3D_V4_LIBRARY", str(named))
    missing = cuda_build.load_v4_cuda_library()  # the real loader
    assert (missing.status, missing.handle) == (cuda_build.CudaStatus.DEVICE_NOT_EXECUTED, None)
    assert missing.reason.startswith("no library: OSError")
    loads = []

    def cdll(name):
        loads.append(name)
        raise OSError(name)

    monkeypatch.setattr(cuda_build.ctypes, "CDLL", cdll)
    cuda_build.load_v4_cuda_library()
    cuda_build.load_v4_cuda_library(explicit)
    monkeypatch.setenv("BSA3D_V4_LIBRARY", "")
    cuda_build.load_v4_cuda_library()
    monkeypatch.delenv("BSA3D_V4_LIBRARY")
    assert cuda_build.load_v4_cuda_library().handle is None
    assert loads == [str(named), str(explicit), str(bundled), str(bundled)]


def test_wheels_keep_the_nodes_inside_the_package(tmp_path):
    nested = f"{PACKAGE}.comfyui_nodes"
    kwargs = setup.build_distribution_kwargs()
    assert kwargs == {
        "cmdclass": {"build_py": setup.BuildPyWithAssets}, "packages": [PACKAGE, nested],
        "package_dir": {PACKAGE: f"src/{PACKAGE}", nested: "comfyui_nodes"},
    }
    assert "comfyui_nodes" not in {*kwargs["packages"], *kwargs["package_dir"]}
    assert setup.build_setup_kwargs()["packages"] == [PACKAGE, "comfyui_nodes"]
    main = (ROOT / "setup.py").read_text().rpartition('if __name__ == "__main__":')[2]
    assert main.strip() == "setup(**build_distribution_kwargs())"
    assert (ROOT / "comfyui_nodes" / "__init__.py").is_file()
    assert comfyui_nodes.NODE_CLASS_MAPPINGS is nodes.NODE_CLASS_MAPPINGS
    assert set(comfyui_nodes.NODE_DISPLAY_NAME_MAPPINGS) == set(nodes.NODE_CLASS_MAPPINGS)
    for name in kwargs["packages"]:  # what build_py copies for this layout
        target = tmp_path / "lib" / name.replace(".", "/")
        target.mkdir(parents=True)
        for source in (ROOT / kwargs["package_dir"][name]).glob("*.py"):
            copyfile(source, target / source.name)
    assert [path.name for path in (tmp_path / "lib").iterdir()] == [PACKAGE]
    code = (f"import json, {nested} as nodes; "
            "print(json.dumps([nodes.__file__, sorted(nodes.NODE_CLASS_MAPPINGS)]))")
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=tmp_path, capture_output=True, text=True,
        env=os.environ | {"PYTHONPATH": str(tmp_path / "lib")}, check=True,
    )
    origin, names = json.loads(result.stdout)
    assert Path(origin).is_relative_to(tmp_path / "lib" / PACKAGE / "comfyui_nodes")
    assert names == sorted(nodes.NODE_CLASS_MAPPINGS)
