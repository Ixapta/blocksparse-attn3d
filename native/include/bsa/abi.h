/* C ABI of the block-sparse attention engine, version 1.
 *
 * Q, K, V and the output are FP32 arrays shaped (heads, tokens, head_dim) with
 * tokens in row-major (T, H, W) order.  Norm affine arrays are shaped
 * (1 or heads, head_dim) for PER_HEAD and ACROSS_HEADS scope respectively.
 * The engine checks every value it can read; the caller guarantees that each
 * buffer has the length implied by the declared counts.
 */
#pragma once

#include <stdint.h>

#define BSA_ABI_VERSION 1u
#define BSA_MAX_HEAD_DIM 128

#if defined(__cplusplus)
#define BSA_API extern "C" __attribute__((visibility("default")))
#else
#define BSA_API __attribute__((visibility("default")))
#endif

/* Numbered from zero.  The last three follow the order of bsa::MmaPath. */
typedef enum bsa_status {
  BSA_OK, BSA_NULL_POINTER, BSA_ABI_VERSION_MISMATCH, BSA_STRUCT_SIZE_MISMATCH, BSA_BAD_GRID,
  BSA_BAD_HEAD_LAYOUT, BSA_BAD_ROPE_SPLIT, BSA_BAD_ROPE_THETA, BSA_BAD_NORM,
  BSA_UNSUPPORTED_DTYPE, BSA_SIZE_OVERFLOW, BSA_BAD_BLOCK_COUNT, BSA_BAD_TOKEN_OFFSETS,
  BSA_INDPTR_BAD_START, BSA_INDPTR_NOT_MONOTONE, BSA_INDPTR_NNZ_MISMATCH, BSA_EMPTY_ROW,
  BSA_INDEX_OUT_OF_RANGE, BSA_ROW_NOT_SORTED, BSA_OUT_OF_MEMORY, BSA_UNKNOWN_SELECTOR,
  BSA_DEVICE_ERROR, BSA_WARP_MMA_NOT_IMPLEMENTED, BSA_WGMMA_NOT_IMPLEMENTED,
  BSA_TCGEN05_NOT_IMPLEMENTED,
} bsa_status;

/* Version 1 computes FP32 only and rejects the rest. */
typedef enum bsa_dtype { BSA_FP32, BSA_FP16, BSA_BF16, BSA_INT8, BSA_FP8 } bsa_dtype;

typedef enum bsa_norm_kind { BSA_RMS_NORM = 0, BSA_LAYER_NORM = 1 } bsa_norm_kind;
typedef enum bsa_norm_scope { BSA_PER_HEAD = 0, BSA_ACROSS_HEADS = 1 } bsa_norm_scope;

/* GENERIC is the portable scalar path; ARCH_MMA is the target's tensor-core path. */
typedef enum bsa_path { BSA_PATH_GENERIC = 0, BSA_PATH_ARCH_MMA = 1 } bsa_path;

/* This list generates both the struct and its exported layout. */
#define BSA_REQUEST_FIELDS(X) \
  X(uint32_t, abi_version, ) X(uint32_t, struct_size, ) X(int64_t, grid, [3]) \
  X(int64_t, block_shape, [3]) X(int64_t, rope_split, [3]) X(int64_t, block_count, ) \
  X(int64_t, nnz, ) X(int64_t, head_count, ) X(int64_t, head_dim, ) X(double, rope_theta, ) \
  X(int32_t, norm_kind, ) X(int32_t, norm_scope, ) X(int32_t, dtype, ) \
  X(const int64_t*, indptr, ) X(const int64_t*, indices, ) \
  X(const int64_t*, block_token_offsets, ) X(const float*, q, ) X(const float*, k, ) \
  X(const float*, v, ) X(const float*, q_weight, ) X(const float*, q_bias, ) \
  X(const float*, k_weight, ) X(const float*, k_bias, ) X(float*, out, )

typedef struct bsa_request {
#define BSA_DECLARE_FIELD(type, name, extent) type name extent;
  BSA_REQUEST_FIELDS(BSA_DECLARE_FIELD)
#undef BSA_DECLARE_FIELD
} bsa_request;

typedef struct bsa_field_layout {
  const char* name;
  uint64_t offset, size;
} bsa_field_layout;

BSA_API uint32_t bsa_abi_version(void);
BSA_API uint64_t bsa_request_size(void);
BSA_API const bsa_field_layout* bsa_request_layout(uint64_t* count);
BSA_API int32_t bsa_arch_traits(int32_t arch, int32_t* mma_path, int32_t* quant_modes);

BSA_API int32_t bsa_host_attention(const bsa_request* request);
/* Fused prologue alone; both outputs are shaped like Q. */
BSA_API int32_t bsa_host_prologue(const bsa_request* request, float* fused_q, float* fused_k);
/* Defined by bsa_kernel.cu only. */
BSA_API int32_t bsa_cuda_attention(const bsa_request* request, int32_t path);
