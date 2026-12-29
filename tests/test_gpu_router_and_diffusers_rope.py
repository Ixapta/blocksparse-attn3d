"""CUDA dispatch against a fake device whose tensors refuse host reads, and QK norm and RoPE."""

import ctypes
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from blocksparse_attn3d import cuda_build as build
from blocksparse_attn3d import sdpa
from blocksparse_attn3d.diffusers_processor import (
    AttentionPatchConfig,
    IxiBlockSparse3DAttnProcessor,
    apply_rotary_emb_to_qk,
)

AUTO, SM89, FAST, _ = sdpa.ExecutionBackend
FP16, BF16, _, FP8 = sdpa.AttentionPrecision
FLAG = build.BSA_V4_FLAG_PREVALIDATED_CSR
NUMPY = {"float16": "f2", "bfloat16": "f4", "float32": "f4", "int32": "i4", "int64": "i8",
         "uint8": "u1"}
MEMORY = {}  # address -> array


class CudaTensor:
    def __init__(self, data, dtype, device="cuda:0", contiguous=True):
        self.data = np.array(data, NUMPY[dtype.removeprefix("torch.")])
        self.shape, self.dtype, self.device = self.data.shape, dtype, device
        self.is_contiguous = lambda: contiguous

    def _refuse(self, *_):
        raise AssertionError("device to host copy")

    cpu = numpy = item = tolist = __array__ = __len__ = __bool__ = _refuse

    def to(self, *targets):
        dtype = [t for t in targets if t.startswith("torch.")] or [self.dtype]
        return CudaTensor(self.data, dtype[0])

    def data_ptr(self):
        MEMORY[self.data.ctypes.data] = self.data
        return self.data.ctypes.data

    def diagonal(self, dim1, dim2):
        assert (dim1, dim2) == (1, 2)
        d = np.arange(min(self.shape[1:]))
        return SimpleNamespace(fill_=lambda value: self.data.__setitem__((slice(None), d, d), value))

    detach = contiguous = lambda self: self
    float = lambda self: self.to("torch.float32")
    transpose = lambda self, a, b: CudaTensor(self.data.swapaxes(a, b), self.dtype)
    reshape = lambda self, *shape: CudaTensor(self.data.reshape(*shape), self.dtype)
    __mul__ = lambda self, x: CudaTensor(self.data * x, self.dtype)


def _topk(x, k, dim, largest, sorted):
    assert (dim, largest, sorted) == (-1, True, False)
    top = np.argsort(-x.data, kind="stable")[..., :k]
    return SimpleNamespace(indices=CudaTensor(top[..., ::-1], "torch.int64"))


def _ops(cc=(8, 6)):
    return SimpleNamespace(
        **{name: f"torch.{name}" for name in NUMPY},
        empty=lambda shape, dtype, device: CudaTensor(np.zeros(shape), dtype, device),
        empty_like=lambda x: CudaTensor(np.zeros(x.shape), x.dtype),
        from_numpy=lambda x: CudaTensor(x, f"torch.{x.dtype}"),
        arange=lambda n, device, dtype: CudaTensor(np.arange(n), dtype, device),
        bmm=lambda a, b: CudaTensor(a.data @ b.data, a.dtype),
        topk=_topk,
        sort=lambda x, dim: SimpleNamespace(values=CudaTensor(np.sort(x.data, dim), x.dtype)),
        cuda=SimpleNamespace(
            device=lambda device: nullcontext(), get_device_capability=lambda: cc,
            current_stream=lambda: SimpleNamespace(cuda_stream=7),
        ),
    )


def _block_means(x):
    blocks = [x[:, i : i + 64] for i in range(0, x.shape[1], 64)]
    return np.stack([(b[:, 8::16] if b.shape[1] > 8 else b[:, :1]).mean(1) for b in blocks], 1)


class Library:
    def __init__(self, status=0):
        self.requests, self.pools, self.status = [], [], status

    def bsa3d_v4_pool_qk_launch(self, ref, qp, kp):
        request = ref._obj
        self.pools.append(request)
        for x, pooled in ((request.q, qp), (request.k, kp)):
            MEMORY[pooled.value][...] = _block_means(MEMORY[x].reshape(-1, *MEMORY[x].shape[-2:]))
        return self.status

    def bsa3d_v4_path_a_launch(self, ref):
        request = ref._obj
        self.requests.append(request)
        q, k, v, ptr, idx = (MEMORY[getattr(request, x)] for x in "q k v indptr indices".split())
        assert (request.nnz, request.mask_rows, request.stream) == (len(idx), len(ptr) - 1, 7)
        MEMORY[request.out][...] = sdpa.block_sparse_sdpa(
            q, k, v, indptr=ptr, indices=idx, scale=request.scale)
        return self.status

    bsa3d_v4_path_b1_launch = bsa3d_v4_path_a_launch

    def bsa3d_v4_b1_workspace_bytes(self, ref):
        return 512


def _tokens(*lead, n=200):
    return np.random.default_rng(n).standard_normal((3, *lead, n, 128)).astype("f2")


def _cuda(arrays):
    return [CudaTensor(x, "torch.float16") for x in arrays]


@pytest.fixture
def device(monkeypatch):
    lib = Library()
    ready = build.V4Library(build.CudaStatus.DEVICE_READY, "", lib)
    monkeypatch.setattr(sdpa, "_torch_ops", lambda torch_ops=None: _ops())
    monkeypatch.setattr(sdpa, "load_v4_cuda_library", lambda: ready)
    return lib


@pytest.mark.parametrize(("backend", "precision", "cc", "want"), [
    (AUTO, FP16, 86, (2, 86, 2)), (AUTO, BF16, 86, (2, 86, 2)), (AUTO, FP16, 89, (1, 89, 3)),
    (FAST, FP16, 89, (2, 86, 2)), (SM89, BF16, 86, (1, 89, 3)), (SM89, FP8, 86, (3, 89, 3)),
    (AUTO, FP8, 89, (3, 89, 3)), (AUTO, FP8, 86, (3, 86, 3)),
])
def test_launch_mode(backend, precision, cc, want):
    assert sdpa.resolve_cuda_launch_mode(backend, precision, cc) == want


@pytest.mark.parametrize("policy", sdpa.DiagonalPolicy)
@pytest.mark.parametrize("sparsity", [0, 0.5, 0.9])
@pytest.mark.parametrize("lead", [(2, 2), (3,)])
def test_device_router_matches_cpu(lead, sparsity, policy):
    q, k, _ = _tokens(*lead)
    lib = Library()
    got = sdpa.online_tile_pooled_csr_cuda(lib, *_cuda((q, k)), sparsity, policy, torch_ops=_ops())
    want = sdpa.online_tile_pooled_csr(q, k, sparsity, diagonal_policy=policy)
    assert len(lib.pools) == 1 and lib.pools[0].is_bf16 == 0
    for x, y in zip(got, want):
        assert (x.dtype, x.device) == ("torch.int32", "cuda:0")
        assert np.array_equal(x.data, y)
    with pytest.raises(RuntimeError, match="BsaV4Status 6"):
        sdpa.online_tile_pooled_csr_cuda(Library(6), *_cuda((q, k)), torch_ops=_ops())


@pytest.mark.parametrize(("kwargs", "reserved"), [
    ({"routing": "ONLINE_TILE_POOLED", "sparsity_target": 0.5}, FLAG),
    ({}, FLAG), ({"csr_validation": "FULL_CONTENT_CHECK"}, 0),
])
def test_cuda_attention_stays_on_device(device, monkeypatch, kwargs, reserved):
    qkv, online = _tokens(2, 2), "routing" in kwargs
    csr = dict(zip(("indptr", "indices"), sdpa.online_tile_pooled_csr(*qkv[:2], 0.5)))
    want = sdpa.block_sparse_sdpa(*qkv, **csr)
    monkeypatch.setattr(sdpa, "online_tile_pooled_csr", None)
    csr = {} if online else {name: CudaTensor(x, "torch.int32") for name, x in csr.items()}
    out = sdpa.block_sparse_sdpa(*_cuda(qkv), **csr, **kwargs)
    np.testing.assert_allclose(out.data, want, atol=2e-3)
    request, = device.requests
    assert request.reserved == reserved and len(device.pools) == online
    assert all(getattr(request, name) == x.data_ptr() for name, x in csr.items())
    assert (request.mode, request.compute_capability, request.min_ctas) == (2, 86, 2)
    assert "torch" not in sys.modules


def test_csr_crossing_between_host_and_device(device):
    qkv, eye = _tokens(2, n=128), np.eye(2, dtype=bool)
    sdpa.block_sparse_sdpa(*_cuda(qkv), mask=eye)
    assert device.requests[0].reserved == FLAG
    with pytest.raises(ValueError, match="range"):
        sdpa.block_sparse_sdpa(*_cuda(qkv), indptr=[0, 1, 2], indices=[0, 2])
    assert len(device.requests) == 1
    csr = [CudaTensor(x, "torch.int32") for x in ([0, 1, 2], [0, 1])]
    for x in csr:  # NumPy tokens need it on the host
        x.cpu = lambda x=x: SimpleNamespace(numpy=lambda: x.data)
    out = sdpa.block_sparse_sdpa(*qkv, indptr=csr[0], indices=csr[1])
    assert np.array_equal(out, sdpa.block_sparse_sdpa(*qkv, mask=eye))


def test_launch_checks_content_by_default_and_sizes_the_workspace():
    qkv, csr, lib = _tokens(2, n=128), (np.arange(3, dtype="i4"), np.arange(2, dtype="i4")), Library()
    sdpa._launch(lib, AUTO, _cuda(qkv), csr, FP8, 0.1, torch_ops=_ops((8, 9)))
    request, = lib.requests
    assert (request.reserved, request.mode, request.workspace_bytes) == (0, 3, 512)
    workspace = MEMORY[request.workspace]
    assert (workspace.shape, workspace.dtype) == ((512,), np.uint8)


@pytest.mark.parametrize(("ptr", "idx", "message"), [
    ({"data": [[0, 1, 2]]}, {}, "shape"), ({"data": [0, 1]}, {}, "shape"),
    ({}, {"dtype": "torch.int64"}, "int32"), ({"device": "cuda:1"}, {}, "device"),
    ({}, {"contiguous": False}, "contiguous"), ({}, {"data": range(5)}, "too many"),
])
def test_device_csr_layout(ptr, idx, message):
    good = [{"data": [0, 1, 2], "dtype": "torch.int32"}, {"data": [0, 1], "dtype": "torch.int32"}]
    sdpa.validate_device_csr_layout(*(CudaTensor(**x) for x in good), 2, 2, 4, "cuda:0")
    bad = [CudaTensor(**x | change) for x, change in zip(good, (ptr, idx))]
    with pytest.raises(ValueError, match=message):
        sdpa.validate_device_csr_layout(*bad, 2, 2, 4, "cuda:0")


def test_ready_libraries_are_cached(monkeypatch, tmp_path):
    path, loads, devices = tmp_path / "lib.so", [], [0, 6]

    def cdll(name):
        loads.append(name)
        if not Path(name).exists():
            raise OSError(name)
        lib = SimpleNamespace(**{x: lambda *_: 0 for x in build._SIGNATURES})
        lib.bsa3d_v4_abi_version = lambda: 4
        lib.bsa3d_v4_request_size = lambda: 128
        lib.bsa3d_v4_arch_capabilities = lambda cc, found=devices: found.pop(0)
        return lib

    monkeypatch.setattr(build.ctypes, "CDLL", cdll)
    build.clear_v4_cuda_library_cache()
    assert build.load_v4_cuda_library(path).handle is None
    path.touch()
    assert build.load_v4_cuda_library(path).handle is None  # no device yet
    first = build.load_v4_cuda_library(path)
    assert first.status == "DEVICE_READY" and len(loads) == 3
    assert first.handle.bsa3d_v4_pool_qk_launch.argtypes[1:] == [ctypes.c_void_p] * 2
    assert build.load_v4_cuda_library(tmp_path / "x" / ".." / "lib.so") is first and len(loads) == 3
    build.clear_v4_cuda_library_cache()
    assert not build._LIBRARY_CACHE


class RMSNorm:
    def __init__(self, width, **attributes):
        self.width = width
        self.__dict__.update(attributes)

    def __call__(self, x):
        if x.shape[-1] != self.width:
            raise RuntimeError("wrong norm width")
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)


X = np.random.default_rng(3).standard_normal((2, 128, 16)).astype("f")
ANGLES = np.random.default_rng(4).uniform(-3, 3, (128, 4)).astype("f")
HALF = np.cos(ANGLES), np.sin(ANGLES)
FULL = tuple(x.repeat(2, -1) for x in HALF)


def _heads(x):
    return x.reshape(2, 128, 2, 8).swapaxes(1, 2)


def _process(norm=None, context=None, **kwargs):
    same = lambda x: x
    attn = SimpleNamespace(heads=2, to_q=same, to_k=lambda x: 2 * x, to_v=same, to_out=same,
                           norm_q=norm, norm_k=norm)
    config = AttentionPatchConfig(sparsity_target=0.5)
    return IxiBlockSparse3DAttnProcessor(config)(attn, X, context, **kwargs)


def _attention(q, k):
    out = sdpa.block_sparse_sdpa(
        q, k, _heads(X), routing="ONLINE_TILE_POOLED", sparsity_target=0.5)
    return out.swapaxes(1, 2).reshape(X.shape)


@pytest.mark.parametrize(("width", "attributes"), [
    (16, {"normalized_shape": (16,)}), (16, {"weight": np.ones(16)}), (16, {"dim": 16}),
    (8, {"normalized_shape": 8}), (8, {"weight": np.ones(8)}), (8, {"dim": -1}), (8, {}),
])
def test_norm_across_or_per_head(width, attributes):
    norm = RMSNorm(width, **attributes)
    qk = (_heads(norm(x)) if width == 16 else norm(_heads(x)) for x in (X, 2 * X))
    assert np.array_equal(_process(norm), _attention(*qk))


@pytest.mark.parametrize("shape", [(4,), (2, 8)])
def test_norm_of_another_width_raises(shape):
    with pytest.raises(ValueError, match="norm"):
        _process(RMSNorm(8, normalized_shape=shape))


@pytest.mark.parametrize("rope", [
    FULL, list(HALF), [x[None, :, None] for x in FULL], [x[None, None] for x in HALF],
    [np.stack([x, x]) for x in FULL], [np.broadcast_to(x, (2, 2, 128, 8)) for x in FULL],
    np.exp(1j * ANGLES),
])
def test_rope_rotates_q_and_k(rope):
    def rotate(x):
        z = (x[..., 0::2] + 1j * x[..., 1::2]) * np.exp(1j * ANGLES)
        return np.stack([z.real, z.imag], -1).reshape(x.shape).astype("f")

    q, k = _heads(X), _heads(2 * X)
    for got, x in zip(apply_rotary_emb_to_qk(q, k, rope), (q, k)):
        np.testing.assert_allclose(got, rotate(x), atol=1e-5)
    out = _process(rotary_emb=rope)
    np.testing.assert_allclose(out, _attention(rotate(q), rotate(k)), atol=2e-3)
    assert not np.allclose(out, _process(), atol=2e-2)
    assert apply_rotary_emb_to_qk(q.astype("f2"), k, rope)[0].dtype == np.float16


def test_rope_identity_and_cross_attention():
    identity = np.ones((128, 8)), np.zeros((128, 8))
    assert np.array_equal(_process(rotary_emb=identity), _process())
    assert np.array_equal(_process(context=X, rotary_emb=FULL), _process(context=X))


@pytest.mark.parametrize("rope", [
    FULL[:1], (FULL[0], HALF[1]), [x[:64] for x in FULL], [x[:, :3] for x in FULL],
    [x[0] for x in FULL], [np.stack([x] * 3) for x in FULL], np.stack(FULL),
    np.exp(1j * ANGLES).repeat(2, -1), (np.exp(1j * ANGLES),) * 2, "rope",
])
def test_malformed_rope_raises(rope):
    with pytest.raises(ValueError):
        _process(rotary_emb=rope)


def test_sources():
    header, cuda = ((build.NATIVE_ROOT / x).read_text() for x in build.V4_SOURCES[1:])
    assert "#define BSA_V4_FLAG_PREVALIDATED_CSR 1\n" in header
    assert "#define BSA_V4_ABI_VERSION 4\n" in header and ctypes.sizeof(build.BsaV4Request) == 128
    assert "cudaDeviceGetAttribute" in cuda and "cudaGetDeviceProperties" not in cuda
    check = cuda[cuda.index("BsaV4Status check_csr") : cuda.index("#define LAUNCH")]
    skip = check.index("if (r.reserved & BSA_V4_FLAG_PREVALIDATED_CSR) return BSA_V4_OK;")
    assert check.index("r.nnz <= i64(rows) * nk") < skip < check.index("cudaMemcpyAsync")
    assert "NEED((r.reserved & ~BSA_V4_FLAG_PREVALIDATED_CSR) == 0, UNSUPPORTED_MODE)" in cuda
    assert "ByteTensor" not in Path(sdpa.__file__).read_text()
