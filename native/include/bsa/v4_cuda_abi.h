/* C ABI of the v4 block-sparse attention kernels: 64x64 blocks, head_dim 128.
 * Pointers are device pointers aligned to 16 bytes.  Tensors are contiguous
 * [batch, heads, tokens, 128] arrays of FP16 or BF16. */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
#define BSA_V4_API extern "C" __attribute__((visibility("default")))
#else
#define BSA_V4_API
#endif

#define BSA_V4_ABI_VERSION 4

/* Bit 0 of BsaV4Request.reserved; the other bits must be 0.
 * 0: the launcher copies the CSR to the host, syncs the stream and checks its content.
 * 1: the caller vouches for the content; only mask_rows and nnz are checked, without a sync. */
#define BSA_V4_FLAG_PREVALIDATED_CSR 1

typedef enum BsaV4Status {
  BSA_V4_OK = 0,
  BSA_V4_ERR_NULL_POINTER = 1, /* null or misaligned */
  BSA_V4_ERR_BAD_SHAPE = 2,    /* extents, scale or workspace size */
  BSA_V4_ERR_BAD_HEAD_DIM = 3,
  BSA_V4_ERR_BAD_CSR = 4,
  BSA_V4_ERR_ARCH_NO_FP8 = 5,
  BSA_V4_ERR_UNSUPPORTED_MODE = 6,
  BSA_V4_ERR_CUDA_ERROR = 7
} BsaV4Status;

typedef enum BsaV4Mode {
  BSA_V4_PATH_A_EXACT_F32PV = 1,
  BSA_V4_PATH_A_SM86_F16PV_FAST = 2,
  BSA_V4_PATH_B1_FP8_QK_OPT_IN = 3
} BsaV4Mode;

typedef struct BsaV4Request {
  const void *q, *k, *v;
  void* out;
  const int32_t *indptr, *indices; /* mask_rows + 1 and nnz entries */
  void* workspace;                 /* Path B1 only */
  void* stream;                    /* cudaStream_t */
  int64_t nnz, workspace_bytes;
  int32_t batch, heads, q_tokens, kv_tokens, head_dim;
  int32_t mask_rows; /* q blocks (shared), or batch * heads * q blocks */
  int32_t mode, compute_capability; /* BsaV4Mode; 86 or 89 */
  int32_t is_bf16, min_ctas;        /* min_ctas: 2 or 3 */
  float scale;                      /* logit scale, > 0 */
  int32_t reserved;                 /* BSA_V4_FLAG_* bits */
} BsaV4Request;

BSA_V4_API int32_t bsa3d_v4_abi_version(void);
BSA_V4_API int64_t bsa3d_v4_request_size(void);
/* Bit (1 << mode) per runnable mode; 0 asks about the current device. */
BSA_V4_API uint32_t bsa3d_v4_arch_capabilities(int32_t compute_capability);
BSA_V4_API int64_t bsa3d_v4_b1_workspace_bytes(const BsaV4Request* request);

/* Launchers validate the CSR before any launch; see BSA_V4_FLAG_PREVALIDATED_CSR. */
BSA_V4_API int32_t bsa3d_v4_path_a_launch(const BsaV4Request* request);
BSA_V4_API int32_t bsa3d_v4_path_b1_launch(const BsaV4Request* request);
/* Writes [batch * heads, blocks, 128] block means of q and k. */
BSA_V4_API int32_t bsa3d_v4_pool_qk_launch(const BsaV4Request* request, void* qp, void* kp);
