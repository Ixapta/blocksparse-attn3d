import hashlib
import json
import re
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from blocksparse_attn3d import AttentionPrecision as Precision
from blocksparse_attn3d import block_sparse_sdpa, online_tile_pooled_csr
from blocksparse_attn3d import cuda_build as build
from blocksparse_attn3d.oracle import V_AMPLITUDE_LIMIT, cosine_similarity

LIMITS = {Precision.EXACT_FP16: 5e-4, Precision.EXACT_BF16: 2e-3, Precision.EXACT_FP32: 1e-5}


def _duck(data):
    t = SimpleNamespace(shape=data.shape, numpy=lambda: data, new_tensor=_duck)
    t.detach = t.float = t.cpu = lambda: t
    return t


def _case(n, lead=(2, 2)):
    rng, blocks = np.random.default_rng(n), -(-n // 64)
    mask = rng.random((*lead, blocks, blocks)) < 0.5
    mask[..., range(blocks), range(blocks)] = True
    mask[..., 0, 1] = False
    q, noise = rng.standard_normal((2, *lead, n, 128), np.float32)
    v = rng.uniform(-V_AMPLITUDE_LIMIT, V_AMPLITUDE_LIMIT, q.shape)  # the limits assume this
    return np.stack([q, 0.5 * q + 0.866 * noise, v]).astype(np.float32), mask


def _dense(q, k, v, mask):
    n = q.shape[-2]
    tokens = mask.repeat(64, -1).repeat(64, -2)[..., :n, :n]
    score = np.where(tokens, q @ k.swapaxes(-1, -2) / np.float32(128**0.5), -np.inf)
    w = np.exp(score - score.max(-1, keepdims=True))
    return w / w.sum(-1, keepdims=True) @ v


@pytest.mark.parametrize("lead", [(2, 2), (3,)])
@pytest.mark.parametrize("n", [128, 144, 184])
@pytest.mark.parametrize("precision", LIMITS)
def test_parity_with_dense(precision, n, lead):
    qkv, mask = _case(n, lead)
    out = block_sparse_sdpa(*qkv, mask=mask, precision=precision)
    want = _dense(*qkv, mask)
    assert np.abs(out - want).max() <= LIMITS[precision]
    assert cosine_similarity(out, want) >= 0.999995
    duck = block_sparse_sdpa(*map(_duck, qkv), mask=mask, precision=precision)
    assert np.array_equal(duck.numpy(), out)
    assert "torch" not in sys.modules


@pytest.mark.parametrize("precision", Precision)
def test_masked_nan_never_leaks(precision):
    (q, k, v), mask = _case(184)
    clean = block_sparse_sdpa(q, k, v, mask=mask, precision=precision)
    k[..., 64:128, :] = v[..., 64:128, :] = np.nan
    dirty = block_sparse_sdpa(q, k, v, mask=mask, precision=precision)
    safe = ~mask[..., 1].repeat(64, -1)[..., :184]
    assert dirty[safe].tobytes() == clean[safe].tobytes()
    assert np.isfinite(clean).all() and np.isnan(dirty[~safe]).all()


def test_fp8_is_close_but_distinct():
    qkv, mask = _case(144)
    out = block_sparse_sdpa(*qkv, mask=mask, precision=Precision.FP8_QK_OPT_IN)
    assert 0.99 < cosine_similarity(out, _dense(*qkv, mask)) < 0.999995


def test_online_routing():
    (q, k, v), _ = _case(376, (2,))
    q[:, 8:64:16], k[:, 200:256:16] = 3, 3
    ptr, idx = online_tile_pooled_csr(q, k, 0.5)
    rows = idx.reshape(2, 6, 3)
    assert np.array_equal(ptr, np.arange(13) * 3)
    assert (np.diff(rows) > 0).all() and 0 <= idx.min() <= idx.max() < 6
    assert (rows == np.arange(6)[:, None]).any(-1).all() and (rows[:, 0] == 3).any(-1).all()
    best = online_tile_pooled_csr(q, k, 0.9, diagonal_policy="SCORE_ONLY")
    assert (best[1].reshape(2, 6)[:, 0] == 3).all()
    static = block_sparse_sdpa(q, k, v, indptr=ptr, indices=idx)
    for _ in range(2):
        out = block_sparse_sdpa(q, k, v, routing="ONLINE_TILE_POOLED", sparsity_target=0.5)
        assert out.tobytes() == static.tobytes()


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"indptr": [0, 2, 1, 3], "indices": [0, 1, 2]}, "monotone"),
        ({"indptr": [0, 2, 3, 4], "indices": [1, 0, 1, 2]}, "increase"),
        ({"indptr": [0, 1, 2, 3], "indices": [0, 1, 3]}, "range"),
        ({"mask": np.ones((2, 3), bool)}, "mask"),
        ({"mask": np.ones((3, 3), bool), "v": np.ones((2, 2, 128, 128))}, "differ"),
        ({"precision": Precision.FP8_QK_OPT_IN, "backend": "CUDA_V4_SM86_FAST"}, "FP8"),
        ({}, "need a CSR or a mask"),
    ],
)
def test_bad_requests_raise(bad, message):
    q, k, v = _case(144)[0]
    with pytest.raises(ValueError, match=message):
        block_sparse_sdpa(**{"q": q, "k": k, "v": v, **bad})


def test_plans_are_not_run(tmp_path):
    for backend in build.CudaBuildBackend:
        for arch in build.CudaArchTarget:
            plan = build.plan_cuda_build(arch, 3, backend, tmp_path)
            assert plan.status == "DEVICE_NOT_EXECUTED" and str(tmp_path) in str(plan.commands)
            assert arch.split(";")[-1] in str(plan.commands)
        for bad in ({"opt_level": -1}, {"opt_level": 4}, {"build_dir": build.NATIVE_ROOT}):
            with pytest.raises(ValueError):
                build.plan_cuda_build(arch, backend=backend, **bad)
    assert f"-O{3}" in str(plan.commands)
    assert build.load_v4_cuda_library(tmp_path / "none").status == "DEVICE_NOT_EXECUTED"


def test_manifest_attests_sources(tmp_path):
    source = build.resolve_native_root()
    root = shutil.copytree(source, tmp_path / "native", copy_function=shutil.copyfile)
    manifest = build.build_v4_cuda_manifest
    sources = {name: (root / name).read_bytes() for name in build.V4_SOURCES}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()}
    digest = hashlib.sha256((json.dumps(hashes, sort_keys=True, separators=(",", ":")) + "\n").encode())
    assert manifest() == manifest(root)
    assert json.loads(manifest()) == {"sources": hashes, "digest": digest.hexdigest()}
    for name, data in sources.items():
        assert not re.search(rb"-O\d", data)
        path = root / name
        path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        assert json.loads(manifest(root))["digest"] != digest.hexdigest()
        path.write_bytes(data)
        assert manifest(root) == manifest()
    cmake, _, cuda = (data.decode() for data in sources.values())
    assert '"86;89"' in cmake and "-O${BSA3D_OPT_LEVEL}" in cmake
    assert "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)" in cuda
    assert "BSA_V4_TARGET_ARCH" in cuda and "ARCH_NO_FP8" in cuda
