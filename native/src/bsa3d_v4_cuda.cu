// v4 block-sparse attention.  Path A: FP16/BF16 QK^T; PV sums in FP32, or per tile in FP16.
// Path B1: opt-in FP8 QK^T, sm_89 only.  __CUDA_ARCH__ is undefined in the host pass, so it
// may only guard device bodies.  This unified source has not been run on a device.
#include "bsa/v4_cuda_abi.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <memory>
#include <new>

#define ARCH BSA_V4_TARGET_ARCH
#if (ARCH != 86 && ARCH != 89 && ARCH != 8689) || \
    (defined(__CUDA_ARCH__) && ARCH != 8689 && __CUDA_ARCH__ != ARCH * 10) || \
    (defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 860 && __CUDA_ARCH__ != 890)
#error "BSA_V4_TARGET_ARCH must be 86, 89 or 8689 and match the device pass"
#endif

#define FN __device__ __forceinline__
#define FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); ++i)
#define NEED(ok, ERR) if (!(ok)) return BSA_V4_ERR_##ERR
#define TRY(check) if (auto s = check) return s

namespace {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using i64 = int64_t;
using Request = const BsaV4Request&;
constexpr int BLOCK = 64, D = 128, MAX_TOKENS = 1 << 30;  // D: head_dim
constexpr int EXACT = BSA_V4_PATH_A_EXACT_F32PV, FAST = BSA_V4_PATH_A_SM86_F16PV_FAST;
constexpr int FP8 = BSA_V4_PATH_B1_FP8_QK_OPT_IN;

__host__ __device__ int nblocks(int tokens) { return (tokens + BLOCK - 1) / BLOCK; }

FN void land() { asm volatile("cp.async.wait_group 0;"); __syncthreads(); }

#define LDMATRIX(TRANS, r, addr) \
  asm volatile("ldmatrix.sync.aligned.m8n8.x4" TRANS ".shared.b16 {%0,%1,%2,%3}, [%4];" \
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr))
#define AB "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
#define MMA_F32(OP) \
  asm volatile(OP " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : AB)

template <bool BF16, bool E4M3>
FN void mma_f32(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
  if constexpr (E4M3) MMA_F32("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32");
  else if constexpr (BF16) MMA_F32("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32");
  else MMA_F32("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32");
}
FN void mma_f16(u32 (&d)[2], const u32 (&a)[4], u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
               "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};" : "+r"(d[0]), "+r"(d[1]) : AB);
}
FN float ex2(float x) {
  asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(x));
  return x;
}

template <class T> FN u32 bits(T x) { return (u32&)x; }
template <bool BF16>
FN u32 pack2(float lo, float hi) {
  return BF16 ? bits(__floats2bfloat162_rn(lo, hi)) : bits(__floats2half2_rn(lo, hi));
}
template <bool BF16>
FN float2 unpack2(u32 raw) {
  return BF16 ? __bfloat1622float2((__nv_bfloat162&)raw) : __half22float2((__half2&)raw);
}

// Swizzled: 16-byte chunk c of row r sits at c ^ (r & 7) of its 128-byte half.
// Rows past the sequence end are zero-filled, never read.
template <int STRIDE>
FN void load_tile(u32 dst, const u8* head, int block, int tokens) {
  int r0 = threadIdx.x >> 3, c0 = threadIdx.x & 7;
  dst += r0 * STRIDE + ((c0 ^ (r0 & 7)) << 4);
  FOR(g, 4) {
    int row = block * BLOCK + g * 16 + r0, size = row < tokens ? 16 : 0;
    auto src = head + i64(size ? row : 0) * STRIDE + c0 * 16;
    FOR(half, STRIDE / 128)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   ::"r"(dst + g * 16 * STRIDE + half * 128), "l"(src + half * 128), "r"(size));
  }
  asm volatile("cp.async.commit_group;");
}
// ldmatrix address of column group p in 16-row group g.
template <int STRIDE>
FN u32 at(u32 buf, int g, int p) {
  int lane = threadIdx.x & 31;
  u32 base = (lane & 15) * STRIDE + (((lane >> 4) ^ (lane & 7)) << 4);
  return buf + g * 16 * STRIDE + (base ^ ((p & 3) << 5)) + (p >> 2) * 128;
}

// One CTA per query block.  In Path B1, q and k are E4M3 and workspace has their scales.
template <bool BF16, bool FP8_QK, bool F16_PV>
FN void attend(Request a) {
  constexpr int QK = FP8_QK ? 128 : 256, PV = 256;  // row bytes
  __shared__ __align__(256) u8 smem[BLOCK * (QK + PV)];  // 24 or 32 KB
  u32 kbuf = u32(__cvta_generic_to_shared(smem)), vbuf = kbuf + BLOCK * QK;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, col = 2 * (lane & 3);
  int nq = nblocks(a.q_tokens), nk = nblocks(a.kv_tokens), qb = blockIdx.x;
  i64 bh = blockIdx.z * a.heads + blockIdx.y;
  auto row = a.indptr + (a.mask_rows == nq ? qb : bh * nq + qb);
  int beg = row[0], end = row[1], tail = a.kv_tokens - (nk - 1) * BLOCK;
  const u8 *k = (u8*)a.k + bh * a.kv_tokens * QK, *v = (u8*)a.v + bh * a.kv_tokens * PV;
  const float* q_scale = (float*)a.workspace;
  auto load_k = [&](int i) { if (i < end) load_tile<QK>(kbuf, k, a.indices[i], a.kv_tokens); };
  auto load_v = [&](int i) { if (i < end) load_tile<PV>(vbuf, v, a.indices[i], a.kv_tokens); };
  float M[2] = {-INFINITY, -INFINITY}, L[2] = {}, O[16][4] = {}, scale = a.scale;
  if (FP8_QK) scale *= q_scale[bh * nq + qb];

  load_tile<QK>(vbuf, (u8*)a.q + bh * a.q_tokens * QK, qb, a.q_tokens);
  load_k(beg);
  land();
  u32 q[QK / 32][4];
  FOR(p, QK / 32) LDMATRIX("", q[p], at<QK>(vbuf, warp, p));
  __syncthreads();
  load_v(beg);

  for (int i = beg; i < end; ++i) {
    int kb = a.indices[i];
    float c = scale, S[8][4] = {}, alpha[2];
    if constexpr (FP8_QK) c *= q_scale[i64(a.batch) * a.heads * nq + bh * nk + kb];
    FOR(p, QK / 32) {
      FOR(j, 4) {
        u32 b[4];
        LDMATRIX("", b, at<QK>(kbuf, j, p));
        FOR(h, 2) mma_f32<BF16, FP8_QK>(S[2 * j + h], q[p], b[h], b[h + 2]);
      }
    }
    land();  // V is here, K is free
    load_k(i + 1);

    if (kb == nk - 1 && tail < BLOCK) {
      FOR(n, 32) if (8 * (n >> 2) + col + (n & 1) >= tail) S[n >> 2][n & 3] = -INFINITY;
    }
    FOR(r, 2) {  // online softmax; alpha rescales earlier blocks
      float mx = -INFINITY, sum = 0.0f;
      FOR(n, 16) mx = fmaxf(mx, S[n >> 1][2 * r + (n & 1)]);
      FOR(s, 2) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1 + s));
      float top = fmaxf(M[r], mx * c);
      alpha[r] = M[r] == -INFINITY ? 0.0f : ex2(M[r] - top);
      M[r] = top;
      FOR(n, 16) {
        float& s = S[n >> 1][2 * r + (n & 1)];
        sum += s = ex2(fmaf(s, c, -top));
      }
      FOR(s, 2) sum += __shfl_xor_sync(~0u, sum, 1 + s);
      L[r] = fmaf(L[r], alpha[r], sum);
    }

    u32 P[4][4];
    FOR(n, 16)
      P[n >> 2][n & 3] = pack2<BF16 && !F16_PV>(S[n >> 1][n % 2 * 2], S[n >> 1][n % 2 * 2 + 1]);
    FOR(p, 8) {
      float(*o)[4] = O + 2 * p;
      u32 t[2][2] = {};
      if (!F16_PV) {
        FOR(n, 8) o[n >> 2][n & 3] *= alpha[(n >> 1) & 1];
      }
      FOR(j, 4) {
        u32 b[4];
        LDMATRIX(".trans", b, at<PV>(vbuf, j, p));
        if (F16_PV && BF16) {
          FOR(n, 4) b[n] = pack2<false>(unpack2<true>(b[n]).x, unpack2<true>(b[n]).y);
        }
        FOR(h, 2) {
          if constexpr (F16_PV) mma_f16(t[h], P[j], b[2 * h], b[2 * h + 1]);
          else mma_f32<BF16, false>(o[h], P[j], b[2 * h], b[2 * h + 1]);
        }
      }
      if (F16_PV) {  // fold the tile's FP16 sum into FP32
        FOR(n, 4) {
          float2 f = unpack2<false>(t[n >> 1][n & 1]);
          float* x = &o[n >> 1][2 * (n & 1)];
          x[0] = fmaf(x[0], alpha[n & 1], f.x);
          x[1] = fmaf(x[1], alpha[n & 1], f.y);
        }
      }
    }
    land();  // next K is here, V is free
    load_v(i + 1);
  }

  FOR(r, 2) {  // an empty row writes zeros
    int token = qb * BLOCK + warp * 16 + (lane >> 2) + 8 * r;
    if (token >= a.q_tokens) continue;
    float inv = L[r] > 0.0f ? 1.0f / L[r] : 0.0f;
    u16* dst = (u16*)a.out + (bh * a.q_tokens + token) * D + col;
    FOR(n, 16) *(u32*)(dst + 8 * n) = pack2<BF16>(O[n][2 * r] * inv, O[n][2 * r + 1] * inv);
  }
}

template <bool IS_BF16, bool USE_F16_PV, int MIN_CTAS>
__global__ void __launch_bounds__(128, MIN_CTAS) bsa3d_path_a_v4_kernel(BsaV4Request a) {
  attend<IS_BF16, false, USE_F16_PV>(a);
}

template <bool IS_BF16>
__global__ void __launch_bounds__(128, 3) bsa3d_path_b1_v4_kernel(BsaV4Request a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  attend<IS_BF16, true, false>(a);
#else
  __trap();
#endif
}

template <bool BF16>
FN void load8(float (&x)[8], const u16* src) {
  uint4 raw = *(uint4*)src;
  FOR(i, 4) {
    float2 f = unpack2<BF16>((&raw.x)[i]);
    x[2 * i] = f.x, x[2 * i + 1] = f.y;
  }
}

// Block-local scaling keeps active logits independent of masked blocks.
template <bool BF16>
__global__ void quantize_kernel(const u16* X, u8* X8, float* scale, int tokens, int blocks) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  __shared__ float peaks[4];
  int tid = threadIdx.x, row = blockIdx.x * BLOCK + (tid >> 4), c = (tid & 15) * 8;
  i64 at = (i64(blockIdx.y) * tokens + row) * D + c;
  float x[8][8], peak = 1e-6f;
  FOR(g, 8) {
    if (row + g * 8 >= tokens) continue;
    load8<BF16>(x[g], X + at + g * 8 * D);
    FOR(j, 8) {
      peak = fmaxf(peak, fabsf(x[g][j]));
    }
  }
  FOR(s, 5) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 1 << s));
  if (tid % 32 == 0) peaks[tid >> 5] = peak;
  __syncthreads();
  FOR(w, 4) peak = fmaxf(peak, peaks[w]);
  if (tid == 0) scale[i64(blockIdx.y) * blocks + blockIdx.x] = peak / 448.0f;
  float inv = 448.0f / peak;  // E4M3 maximum
  FOR(g, 8) {
    if (row + g * 8 >= tokens) continue;
    u16* dst = (u16*)(X8 + at + g * 8 * D);
    FOR(j, 4) asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(dst[j])
                               : "f"(x[g][2 * j + 1] * inv), "f"(x[g][2 * j] * inv));
  }
#else
  __trap();
#endif
}

// Mean of tokens 8, 24, 40, 56 of a block; short tails use token 0.
template <bool IS_BF16>
__global__ void pool_qk_sampled_kernel(const u16* X, u16* Xp, int tokens, int blocks) {
  int base = blockIdx.x * BLOCK;
  const u16* x = X + (i64(blockIdx.y) * tokens + base) * D + threadIdx.x;
  float sum = 0.0f;
  int count = 0;
  for (int t = 8; t < BLOCK && base + t < tokens; t += 16, ++count)
    sum += unpack2<IS_BF16>(x[t * D]).x;
  if (!count) sum = unpack2<IS_BF16>(x[0]).x, count = 1;
  Xp[(i64(blockIdx.y) * blocks + blockIdx.x) * D + threadIdx.x] =
      u16(pack2<IS_BF16>(sum / count, 0.0f));
}

int device_cc() {
  int device = 0, major = 0, minor = 0;
  if (cudaGetDevice(&device)) return 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device)) return 0;
  if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device)) return 0;
  return major * 10 + minor;
}

bool aligned(const void* p) { return p && (uintptr_t)p % 16 == 0; }
BsaV4Status check_shape(Request r) {
  NEED(r.head_dim == D, BAD_HEAD_DIM);
  for (int n : {r.batch, r.heads, r.q_tokens, r.kv_tokens})
    NEED(n > 0 && n <= MAX_TOKENS, BAD_SHAPE);
  NEED(i64(r.batch) * r.heads <= 65535, BAD_SHAPE);
  NEED(i64(r.batch) * r.heads <= MAX_TOKENS / nblocks(r.q_tokens), BAD_SHAPE);
  NEED(aligned(r.q) && aligned(r.k), NULL_POINTER);
  return BSA_V4_OK;
}

// Validates the arrays the kernel will read; this syncs the stream unless the caller vouches
// for their content.
BsaV4Status check_csr(Request r) {
  int rows = r.mask_rows, nq = nblocks(r.q_tokens), nk = nblocks(r.kv_tokens);
  if (rows != nq) NEED(rows == r.batch * r.heads * nq, BAD_CSR);
  NEED(r.nnz >= 0 && r.nnz <= i64(rows) * nk, BAD_CSR);
  if (r.reserved & BSA_V4_FLAG_PREVALIDATED_CSR) return BSA_V4_OK;
  std::unique_ptr<int32_t[]> host(new (std::nothrow) int32_t[rows + 1 + r.nnz]);
  NEED(host, CUDA_ERROR);
  int32_t *indptr = host.get(), *indices = indptr + rows + 1;
  auto stream = (cudaStream_t)r.stream;
  auto kind = cudaMemcpyDeviceToHost;
  NEED(!cudaMemcpyAsync(indptr, r.indptr, i64(rows) * 4 + 4, kind, stream), CUDA_ERROR);
  if (r.nnz) NEED(!cudaMemcpyAsync(indices, r.indices, r.nnz * 4, kind, stream), CUDA_ERROR);
  NEED(!cudaStreamSynchronize(stream), CUDA_ERROR);
  NEED(indptr[0] == 0 && indptr[rows] == r.nnz, BAD_CSR);
  for (int row = 0; row < rows; ++row) {
    int end = indptr[row + 1];
    NEED(end >= indptr[row] && end <= r.nnz, BAD_CSR);
    for (int i = indptr[row], last = -1; i < end; last = indices[i++])
      NEED(indices[i] > last && indices[i] < nk, BAD_CSR);
  }
  return BSA_V4_OK;
}

#define LAUNCH(GRID, ...) (__VA_ARGS__)<<<GRID, 128, 0, (cudaStream_t)a.stream>>>

template <bool BF16>
void launch(BsaV4Request a) {
  int nq = nblocks(a.q_tokens), nk = nblocks(a.kv_tokens);
  i64 heads = a.batch * a.heads;
  a.scale *= 1.442695041f;  // log2(e), for ex2
  if (a.mode == FP8) {
    u8 *q8 = (u8*)a.workspace, *k8 = q8 + heads * a.q_tokens * D;
    float *q_scale = (float*)(k8 + heads * a.kv_tokens * D), *k_scale = q_scale + heads * nq;
    LAUNCH(dim3(nq, heads), quantize_kernel<BF16>)(
        (u16*)a.q, q8, q_scale, a.q_tokens, nq);
    LAUNCH(dim3(nk, heads), quantize_kernel<BF16>)(
        (u16*)a.k, k8, k_scale, a.kv_tokens, nk);
    a.q = q8, a.k = k8, a.workspace = q_scale;
  }
  auto kernel = a.min_ctas == 3 ? bsa3d_path_a_v4_kernel<BF16, false, 3>
                                : bsa3d_path_a_v4_kernel<BF16, false, 2>;
  if (a.mode == FAST) kernel = bsa3d_path_a_v4_kernel<BF16, true, 2>;
  if (a.mode == FP8) kernel = bsa3d_path_b1_v4_kernel<BF16>;
  LAUNCH(dim3(nq, a.heads, a.batch), kernel)(a);
}

void launch_pool(Request a, const void* x, void* xp, int tokens) {
  int blocks = nblocks(tokens);
  auto kernel = a.is_bf16 ? pool_qk_sampled_kernel<true> : pool_qk_sampled_kernel<false>;
  LAUNCH(dim3(blocks, a.batch * a.heads), kernel)((u16*)x, (u16*)xp, tokens, blocks);
}

int32_t checked_launch(Request r) {
  NEED((r.reserved & ~BSA_V4_FLAG_PREVALIDATED_CSR) == 0, UNSUPPORTED_MODE);
  TRY(check_shape(r));
  NEED(aligned(r.v) && aligned(r.out) && r.indptr, NULL_POINTER);
  if (r.nnz) NEED(r.indices, NULL_POINTER);
  NEED(r.scale > 0.0f && r.scale < INFINITY, BAD_SHAPE);
  auto refused = r.mode == FP8 ? BSA_V4_ERR_ARCH_NO_FP8 : BSA_V4_ERR_UNSUPPORTED_MODE;
  if (!(bsa3d_v4_arch_capabilities(r.compute_capability) >> r.mode & 1)) return refused;
  int device = device_cc();
  NEED(device, CUDA_ERROR);
  if (device != r.compute_capability) return refused;
  if (r.mode == FP8) {
    NEED(aligned(r.workspace), NULL_POINTER);
    NEED(r.workspace_bytes >= bsa3d_v4_b1_workspace_bytes(&r), BAD_SHAPE);
  }
  TRY(check_csr(r));
  r.is_bf16 ? launch<true>(r) : launch<false>(r);
  NEED(!cudaGetLastError(), CUDA_ERROR);
  return BSA_V4_OK;
}

}  // namespace

int32_t bsa3d_v4_abi_version(void) { return BSA_V4_ABI_VERSION; }
int64_t bsa3d_v4_request_size(void) { return sizeof(BsaV4Request); }

uint32_t bsa3d_v4_arch_capabilities(int32_t cc) {
  if (cc == 0) cc = device_cc();
  if (cc == 86 && ARCH != 89) return 1u << EXACT | 1u << FAST;
  if (cc == 89 && ARCH != 86) return 1u << EXACT | 1u << FP8;
  return 0;
}

int64_t bsa3d_v4_b1_workspace_bytes(const BsaV4Request* r) {
  if (!r || check_shape(*r)) return 0;
  int q = r->q_tokens, k = r->kv_tokens;
  return i64(r->batch) * r->heads * ((i64(q) + k) * D + (nblocks(q) + nblocks(k)) * 4);
}

int32_t bsa3d_v4_path_a_launch(const BsaV4Request* r) {
  NEED(r, NULL_POINTER);
  if (r->mode != EXACT) NEED(r->mode == FAST, UNSUPPORTED_MODE);
  if (r->min_ctas != 2) NEED(r->min_ctas == 3 && r->mode == EXACT, UNSUPPORTED_MODE);
  return checked_launch(*r);
}

int32_t bsa3d_v4_path_b1_launch(const BsaV4Request* r) {
  NEED(r, NULL_POINTER);
  NEED(r->mode == FP8, UNSUPPORTED_MODE);
  return checked_launch(*r);
}

int32_t bsa3d_v4_pool_qk_launch(const BsaV4Request* r, void* qp, void* kp) {
  NEED(r && qp && kp, NULL_POINTER);
  TRY(check_shape(*r));
  NEED(bsa3d_v4_arch_capabilities(0), UNSUPPORTED_MODE);
  launch_pool(*r, r->q, qp, r->q_tokens);
  launch_pool(*r, r->k, kp, r->kv_tokens);
  NEED(!cudaGetLastError(), CUDA_ERROR);
  return BSA_V4_OK;
}
