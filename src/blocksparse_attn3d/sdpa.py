"""Block-sparse attention on (B, H, N, D) or (H, N, D) data."""

from enum import StrEnum
from math import prod

import numpy as np

from blocksparse_attn3d.cuda_build import (
    BSA_V4_FLAG_PREVALIDATED_CSR,
    BsaV4Request,
    launch,
    launch_pool_qk,
    load_v4_cuda_library,
)
from blocksparse_attn3d.oracle import STORAGE_ROUNDING, Precision, stable_softmax
from blocksparse_attn3d.quant_reference import E4M3_MAX, round_to_e4m3, symmetric_scale


class AttentionPrecision(StrEnum):
    EXACT_FP16 = "EXACT_FP16"
    EXACT_BF16 = "EXACT_BF16"
    EXACT_FP32 = "EXACT_FP32"
    FP8_QK_OPT_IN = "FP8_QK_OPT_IN"  # V stays FP16


class ExecutionBackend(StrEnum):
    AUTO = "AUTO"
    CUDA_V4_SM89 = "CUDA_V4_SM89"
    CUDA_V4_SM86_FAST = "CUDA_V4_SM86_FAST"
    NUMPY_REFERENCE = "NUMPY_REFERENCE"


class RoutingMode(StrEnum):
    STATIC_CSR = "STATIC_CSR"
    ONLINE_TILE_POOLED = "ONLINE_TILE_POOLED"


class DiagonalPolicy(StrEnum):
    FORCE_DIAGONAL = "FORCE_DIAGONAL"
    SCORE_ONLY = "SCORE_ONLY"


class CsrValidationMode(StrEnum):
    """How a CSR that is already on the CUDA device is checked before a launch."""

    HOST_SHAPE_ONLY = "HOST_SHAPE_ONLY"  # metadata only, no sync; the caller vouches for content
    FULL_CONTENT_CHECK = "FULL_CONTENT_CHECK"  # the library copies it to the host


_FP16, _BF16, _FP32, _FP8 = AttentionPrecision
_AUTO, _SM89, _FAST, _ = ExecutionBackend
_STORAGE = {
    _FP16: Precision.FP16, _BF16: Precision.BF16, _FP32: Precision.FP32, _FP8: Precision.FP16
}


def _require(ok, text):
    if not ok:
        raise ValueError(text)


def _tokens(x):
    x = x if isinstance(x, np.ndarray) else x.detach().float().cpu().numpy()
    _require(x.dtype.kind == "f", "tokens must be floats")
    return x.astype(np.float32).reshape(-1, *x.shape[-2:])


def _check_tokens(q, k, v, block_size):
    _require(len(q.shape) in (3, 4) and 0 not in (*q.shape, *k.shape), "bad token shape")
    same = (*q.shape[:-2], q.shape[-1]) == (*k.shape[:-2], k.shape[-1])
    _require(same and k.shape == v.shape, "token shapes differ")
    _require(block_size == 64, "block_size must be 64")


def validate_csr_indices(indptr, indices, num_q_blocks, num_kv_blocks):
    """The CSR as int32, or ValueError; no repairs."""
    ptr, idx = np.asarray(indptr), np.asarray(indices)
    _require(ptr.shape == (num_q_blocks + 1,) and idx.ndim == 1, "bad CSR shape")
    _require({ptr.dtype.kind, idx.dtype.kind} <= {*"iu"}, "CSR must be integers")
    _require(np.all(ptr[1:] >= ptr[:-1]), "indptr is not monotone")
    _require(ptr[0] == 0 and ptr[-1] == idx.size, "indptr must span indices")
    _require(np.all((idx >= 0) & (idx < num_kv_blocks)), "block index out of range")
    ptr, idx = ptr.astype(np.int32), idx.astype(np.int32)
    rows = np.repeat(np.arange(num_q_blocks), np.diff(ptr))
    _require(np.all((np.diff(idx) > 0) | (np.diff(rows) > 0)), "indices must increase")
    return ptr, idx


def validate_device_csr_layout(
    indptr, indices, num_q_blocks, num_kv_blocks, batch_heads, device
):
    """Checks a device CSR from host-side metadata alone; its content is not read."""
    for x in (indptr, indices):
        _require(len(x.shape) == 1, "bad CSR shape")
        _require(str(x.dtype).rpartition(".")[2] == "int32", "a device CSR must be int32")
        _require(str(x.device) == str(device), "the CSR and q are on different devices")
        _require(x.is_contiguous(), "a device CSR must be contiguous")
    rows = indptr.shape[0] - 1
    _require(rows in (num_q_blocks, batch_heads * num_q_blocks), "bad CSR shape")
    _require(indices.shape[0] <= rows * num_kv_blocks, "too many CSR indices")
    return indptr, indices


def _pool(x):
    """Block means of tokens 8, 24, 40, 56, else token 0."""
    n = x.shape[1]
    picks = [[*range(i + 8, min(i + 64, n), 16)] or [i] for i in range(0, n, 64)]
    return np.stack([x[:, p].mean(1) for p in picks], 1)


def online_tile_pooled_csr(
    q, k, sparsity_target=0.8, block_size=64, diagonal_policy=DiagonalPolicy.FORCE_DIAGONAL
):
    """Per-head top-K blocks by pooled score; ties: lower index."""
    _check_tokens(q, k, k, block_size)
    _require(0 <= sparsity_target < 1, "bad sparsity_target")
    score = _pool(_tokens(q)) @ _pool(_tokens(k)).swapaxes(1, 2) * q.shape[-1] ** -0.5
    _require(np.all(np.isfinite(score)), "non-finite scores")
    heads, nq, nk = score.shape
    if DiagonalPolicy(diagonal_policy) is DiagonalPolicy.FORCE_DIAGONAL:
        d = range(min(nq, nk))
        score[:, d, d] = np.inf
    keep = max(1, int((1 - sparsity_target) * nk + 0.5))
    top = np.sort(np.argsort(-score, kind="stable")[..., :keep]).ravel()
    return validate_csr_indices(np.arange(heads * nq + 1) * keep, top, heads * nq, nk)


def _torch_ops(torch_ops=None):
    """The given operations, else torch, which only CUDA dispatch may import."""
    if torch_ops is None:
        import torch as torch_ops
    return torch_ops


def _request(ops, q, k, **fields):
    batch, heads, q_tokens, head_dim = (1, *q.shape)[-4:]
    return BsaV4Request(
        q=q.data_ptr(), k=k.data_ptr(), stream=ops.cuda.current_stream().cuda_stream,
        batch=batch, heads=heads, q_tokens=q_tokens, kv_tokens=k.shape[-2], head_dim=head_dim,
        is_bf16=q.dtype == ops.bfloat16, **fields,
    )


def online_tile_pooled_csr_cuda(
    lib, q_dev, k_dev, sparsity_target=0.8, diagonal_policy=DiagonalPolicy.FORCE_DIAGONAL,
    *, torch_ops=None
):
    """online_tile_pooled_csr on the device, without a host sync.

    q_dev and k_dev are contiguous FP16 or BF16.  Any of several tied blocks may be kept, and
    non-finite scores are not reported, as that would need a sync.
    """
    _check_tokens(q_dev, k_dev, k_dev, 64)
    _require(q_dev.shape[-1] == 128, "needs D = 128")
    _require(0 <= sparsity_target < 1, "bad sparsity_target")
    policy, ops = DiagonalPolicy(diagonal_policy), _torch_ops(torch_ops)
    device, dtype = q_dev.device, q_dev.dtype
    _require(dtype in (ops.float16, ops.bfloat16) and k_dev.dtype == dtype, "needs FP16 or BF16")
    _require(q_dev.is_contiguous() and k_dev.is_contiguous(), "tokens must be contiguous")
    heads = prod(q_dev.shape[:-2])
    nq, nk = (-(-x.shape[-2] // 64) for x in (q_dev, k_dev))
    keep = max(1, int((1 - sparsity_target) * nk + 0.5))
    qp, kp = (ops.empty((heads, n, 128), dtype=dtype, device=device) for n in (nq, nk))
    with ops.cuda.device(device):
        launch_pool_qk(lib, _request(ops, q_dev, k_dev), qp.data_ptr(), kp.data_ptr())
    scores = ops.bmm(qp.float(), kp.float().transpose(1, 2)) * 128**-0.5
    if policy is DiagonalPolicy.FORCE_DIAGONAL:
        scores.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    top = ops.topk(scores, k=keep, dim=-1, largest=True, sorted=False).indices
    indices = ops.sort(top, dim=-1).values.to(ops.int32).reshape(-1).contiguous()
    return ops.arange(heads * nq + 1, device=device, dtype=ops.int32) * keep, indices


def _on_cuda(x):
    return "cuda" in str(getattr(x, "device", ""))


def _host(x):
    return x.detach().cpu().numpy() if _on_cuda(x) else x


def _static_csr(q, k, csr, mask):
    csr, mask = [_host(x) for x in csr], _host(mask)
    nq, nk = (-(-x.shape[-2] // 64) for x in (q, k))
    _require([x is None for x in csr] == [mask is not None] * 2, "need a CSR or a mask")
    if mask is not None:
        mask = np.asarray(mask)
        shapes = (nq, nk), (*q.shape[:-2], nq, nk)
        _require(mask.dtype == bool and mask.shape in shapes, "bad block mask")
        csr = np.append(0, np.cumsum(mask.sum(-1))), np.nonzero(mask)[-1]
    rows = nq if np.shape(csr[0]) == (nq + 1,) else nq * np.prod(q.shape[:-2])
    return validate_csr_indices(*csr, rows, nk)


def _fp8(x):
    if not np.isfinite(x).all():
        return x * np.nan
    scale = symmetric_scale(x, E4M3_MAX)
    return round_to_e4m3(x / scale) * scale


def _reference(qkv, csr, precision, scale):
    """NumPy; FP8 scales are per block."""
    like, (ptr, idx) = qkv[0], csr
    store = STORAGE_ROUNDING[_STORAGE[precision]]
    q, k, v = (store(_tokens(x)) for x in qkv)
    out, nq = np.zeros_like(q), -(-q.shape[1] // 64)
    for i in range(len(q) * nq):
        row = i % (len(ptr) - 1)
        blocks = i % nq, *idx[ptr[row] : ptr[row + 1]]
        at, *active = ((i // nq, slice(b * 64, b * 64 + 64)) for b in blocks)
        if not active:
            continue
        rows, keys = q[at], [k[b] for b in active]
        if precision is _FP8:
            rows, keys = _fp8(rows), [_fp8(x) for x in keys]
        w = stable_softmax(rows @ np.concatenate(keys).T * scale)
        out[at] = w @ np.concatenate([v[b] for b in active])
    out = store(out).reshape(like.shape)
    return out.astype(like.dtype) if isinstance(like, np.ndarray) else like.new_tensor(out)


def resolve_cuda_launch_mode(
    backend: ExecutionBackend, precision: AttentionPrecision, compute_capability: int
) -> tuple[int, int, int]:
    """(BsaV4Mode, target compute capability, min_ctas)."""
    if precision is _FP8:
        return 3, 89 if backend is _SM89 else compute_capability, 3
    if backend is _FAST:
        return 2, 86, 2
    if backend is _SM89:
        return 1, 89, 3
    return (2, 86, 2) if compute_capability == 86 else (1, compute_capability, 3)


def _storage_tensors(ops, qkv, precision):
    dtype = ops.bfloat16 if precision is _BF16 else ops.float16
    return [x.detach().to(qkv[0].device, dtype).contiguous() for x in qkv]


def _launch(lib, backend, qkv, csr, precision, scale, csr_prevalidated=None, torch_ops=None):
    """Runs the kernels; without csr_prevalidated the library checks the CSR content."""
    ops, q = _torch_ops(torch_ops), qkv[0]
    *qk, v = _storage_tensors(ops, qkv, precision)
    ptr, idx = (x if _on_cuda(x) else ops.from_numpy(x).to(q.device) for x in csr)
    out = ops.empty_like(qk[0])
    with ops.cuda.device(q.device):
        cc = int("%d%d" % ops.cuda.get_device_capability())
        mode, cc, min_ctas = resolve_cuda_launch_mode(backend, precision, cc)
        request = _request(
            ops, *qk, v=v.data_ptr(), out=out.data_ptr(), indptr=ptr.data_ptr(),
            indices=idx.data_ptr(), nnz=idx.shape[0], mask_rows=ptr.shape[0] - 1,
            mode=mode, compute_capability=cc, min_ctas=min_ctas, scale=scale,
            reserved=BSA_V4_FLAG_PREVALIDATED_CSR if csr_prevalidated else 0,
        )
        launch(lib, request, lambda nbytes: ops.empty(nbytes, dtype=ops.uint8, device=q.device))
    return out.to(q.dtype)


def block_sparse_sdpa(
    q, k, v, *, indptr=None, indices=None, mask=None, precision=_FP16, backend=_AUTO,
    routing=RoutingMode.STATIC_CSR, sparsity_target=0.8, scale=None, block_size=64,
    diagonal_policy=DiagonalPolicy.FORCE_DIAGONAL,
    csr_validation=CsrValidationMode.HOST_SHAPE_ONLY,
):
    """Attention over active blocks; zeros where a row has none.

    The CSR or bool mask is shared or per head.  If CUDA cannot run, AUTO uses the
    reference on the same mask; a CUDA backend raises.  csr_validation is for a CUDA CSR.
    """
    precision, backend = AttentionPrecision(precision), ExecutionBackend(backend)
    policy, checking = DiagonalPolicy(diagonal_policy), CsrValidationMode(csr_validation)
    _require((precision, backend) != (_FP8, _FAST), "sm_86 has no FP8")
    _check_tokens(q, k, v, block_size)
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    _require(0 < scale < np.inf, "bad scale")
    csr, online = (indptr, indices), RoutingMode(routing) is RoutingMode.ONLINE_TILE_POOLED
    if online:
        _require(indptr is indices is mask is None, "routing takes no mask")
    fits = precision is not _FP32 and q.shape[-1] == 128 and _on_cuda(q)
    if backend in (_SM89, _FAST) or (fits and backend is _AUTO):
        lib = load_v4_cuda_library()
        if lib.handle:
            _require(fits, "needs CUDA tensors, D = 128, not FP32")
            ops, prevalidated = _torch_ops(), True
            data = _storage_tensors(ops, (q, k, v), precision)
            if online:
                csr = online_tile_pooled_csr_cuda(
                    lib.handle, *data[:2], sparsity_target, policy, torch_ops=ops
                )
            elif mask is None and all(map(_on_cuda, csr)):
                nq, nk = (-(-x.shape[-2] // 64) for x in (q, k))
                csr = validate_device_csr_layout(*csr, nq, nk, prod(q.shape[:-2]), q.device)
                prevalidated = checking is CsrValidationMode.HOST_SHAPE_ONLY
            else:
                csr = _static_csr(q, k, csr, mask)
            out = _launch(lib.handle, backend, data, csr, precision, scale, prevalidated, ops)
            return out.to(q.dtype)
        if backend is not _AUTO:
            raise RuntimeError(f"{backend}: {lib.status}, {lib.reason}")
    if online:
        csr = online_tile_pooled_csr(q, k, sparsity_target, block_size, policy)
    else:
        csr = _static_csr(q, k, csr, mask)
    return _reference((q, k, v), csr, precision, scale)
