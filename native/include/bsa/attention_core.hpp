// Request checks, CSR traversal, fused QK-norm + 3D-RoPE prologue and online
// softmax.  attend_tile() is the whole algorithm; the host engine and the CUDA
// kernel instantiate it and differ only in the executor that runs each phase.
#pragma once

#include <bsa/abi.h>

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define BSA_HD __host__ __device__
#define BSA_EXEC_TEMPLATE _Pragma("nv_exec_check_disable")
#else
#define BSA_HD
#define BSA_EXEC_TEMPLATE
#endif

namespace bsa {

using i64 = std::int64_t;

inline constexpr i64 kQueryTile = 16;
inline constexpr i64 kKeyTile = 16;
inline constexpr i64 kMaxHeadDim = BSA_MAX_HEAD_DIM;
inline constexpr float kNormEps = 1e-6f;

struct NormStat {
  float shift, inverse;
};

struct Operand {
  const float *x, *weight, *bias;
  const NormStat* stats;
};

// Plain data, so that it can be passed to a kernel by value.
struct EngineView {
  const i64 *indptr, *indices;
  Operand q, k;
  const float* v;
  float* out;
  const float* rope;  // (cos, sin) pairs, one section per axis
  i64 rope_start[3], rope_split[3], grid[3], block_shape[3], blocks[3];
  i64 heads, dim, tokens, block_count;
  float logit_scale;
  bool centered, across_heads;
};

struct Token {
  i64 index;
  i64 position[3];
};

struct SoftmaxState {
  float peak, total;
};

struct TileScratch {
  float q[kQueryTile * kMaxHeadDim], acc[kQueryTile * kMaxHeadDim];
  float k[kKeyTile * kMaxHeadDim], v[kKeyTile * kMaxHeadDim];
  float weight[kQueryTile * kKeyTile];
  float rescale[kQueryTile];
  SoftmaxState state[kQueryTile];
};

BSA_HD constexpr i64 smaller(i64 a, i64 b) { return a < b ? a : b; }
BSA_HD constexpr i64 ceil_div(i64 a, i64 b) { return a / b + (a % b != 0 ? 1 : 0); }

struct BlockBox {
  i64 origin[3], extent[3];
};

// Blocks are row-major over the block grid; boundary blocks may be partial.
BSA_HD inline BlockBox block_box(const i64* grid, const i64* shape, const i64* blocks, i64 block) {
  const i64 at[3] = {block / (blocks[1] * blocks[2]), block / blocks[2] % blocks[1],
                     block % blocks[2]};
  BlockBox box{};
  for (int axis = 0; axis < 3; ++axis) {
    box.origin[axis] = at[axis] * shape[axis];
    box.extent[axis] = smaller(shape[axis], grid[axis] - box.origin[axis]);
  }
  return box;
}

BSA_HD inline i64 box_tokens(const BlockBox& box) {
  return box.extent[0] * box.extent[1] * box.extent[2];
}

BSA_HD inline BlockBox block_box(const EngineView& e, i64 block) {
  return block_box(e.grid, e.block_shape, e.blocks, block);
}

BSA_HD inline Token token_in_box(const EngineView& e, const BlockBox& box, i64 local) {
  const i64 t = box.origin[0] + local / (box.extent[1] * box.extent[2]);
  const i64 h = box.origin[1] + local / box.extent[2] % box.extent[1];
  const i64 w = box.origin[2] + local % box.extent[2];
  return {(t * e.grid[1] + h) * e.grid[2] + w, {t, h, w}};
}

BSA_HD inline i64 stat_count(const EngineView& e) {
  return e.across_heads ? e.tokens : e.heads * e.tokens;
}

// Norm statistics of one token: over one head, or over all heads of the token.
BSA_HD inline NormStat norm_stat(const EngineView& e, const Operand& operand, i64 slot) {
  const i64 token = slot % e.tokens;
  const i64 first = slot / e.tokens;
  const i64 last = e.across_heads ? e.heads : first + 1;
  const float channels = (last - first) * e.dim;
  // Per-head partial sums keep the FP32 rounding error independent of the head count.
  const auto mean_of = [&](auto term) {
    float sum = 0.0f;
    for (i64 head = first; head < last; ++head) {
      const float* x = operand.x + (head * e.tokens + token) * e.dim;
      float partial = 0.0f;
      for (i64 c = 0; c < e.dim; ++c) partial += term(x[c]);
      sum += partial;
    }
    return sum / channels;
  };
  const float mean = e.centered ? mean_of([](float x) { return x; }) : 0.0f;
  const float energy = mean_of([mean](float x) { return (x - mean) * (x - mean); });
  return {mean, 1.0f / std::sqrt(energy + kNormEps)};
}

// Loads one channel pair with the norm gain folded into the rotation:
// out = inverse * R(w * (x - shift)) + R(bias).  No normalized copy exists.
BSA_HD inline void load_fused_pair(const EngineView& e, const Operand& operand, i64 head,
                                   const Token& token, i64 pair, float* row) {
  int axis = 0;
  i64 local = pair;
  while (local >= e.rope_split[axis] / 2) local -= e.rope_split[axis++] / 2;
  const float* turn = e.rope + e.rope_start[axis] +
                      2 * (token.position[axis] * (e.rope_split[axis] / 2) + local);
  const float cosine = turn[0], sine = turn[1];

  const i64 affine = (e.across_heads ? head * e.dim : 0) + 2 * pair;
  const float w_even = operand.weight[affine], w_odd = operand.weight[affine + 1];
  const float b_even = e.centered ? operand.bias[affine] : 0.0f;
  const float b_odd = e.centered ? operand.bias[affine + 1] : 0.0f;

  const NormStat stat = operand.stats[(e.across_heads ? 0 : head * e.tokens) + token.index];
  const float* x = operand.x + (head * e.tokens + token.index) * e.dim + 2 * pair;
  const float even = x[0] - stat.shift, odd = x[1] - stat.shift;
  row[2 * pair] = stat.inverse * (even * (w_even * cosine) - odd * (w_odd * sine)) +
                  (b_even * cosine - b_odd * sine);
  row[2 * pair + 1] = stat.inverse * (even * (w_even * sine) + odd * (w_odd * cosine)) +
                      (b_even * sine + b_odd * cosine);
}

// Turns a row of logits into weights relative to the new running peak and
// returns the factor by which everything accumulated so far must shrink.
BSA_HD inline float absorb_logits(SoftmaxState& state, float* row, i64 count) {
  float peak = state.peak;
  for (i64 i = 0; i < count; ++i) peak = row[i] > peak ? row[i] : peak;
  const float rescale = std::exp(state.peak - peak);
  float total = state.total * rescale;
  for (i64 i = 0; i < count; ++i) {
    row[i] = std::exp(row[i] - peak);
    total += row[i];
  }
  state = {peak, total};
  return rescale;
}

// Attention output of up to kQueryTile query tokens of one block row and head.
// The items of a phase are independent; each phase ends with a barrier.
BSA_EXEC_TEMPLATE
template <class Exec>
BSA_HD void attend_tile(const Exec& exec, const EngineView& e, TileScratch& s, i64 head, i64 row,
                        i64 first) {
  const BlockBox query_box = block_box(e, row);
  const i64 queries = smaller(kQueryTile, box_tokens(query_box) - first);
  const i64 dim = e.dim;
  const i64 pairs = dim / 2;

  exec.for_each(queries * pairs, [&](i64 i) {
    const Token token = token_in_box(e, query_box, first + i / pairs);
    load_fused_pair(e, e.q, head, token, i % pairs, s.q + i / pairs * dim);
  });
  exec.for_each(queries, [&](i64 q) { s.state[q] = {-INFINITY, 0.0f}; });
  exec.for_each(queries * dim, [&](i64 i) { s.acc[i] = 0.0f; });

  for (i64 entry = e.indptr[row]; entry < e.indptr[row + 1]; ++entry) {
    const BlockBox key_box = block_box(e, e.indices[entry]);
    const i64 block_keys = box_tokens(key_box);
    for (i64 start = 0; start < block_keys; start += kKeyTile) {
      const i64 keys = smaller(kKeyTile, block_keys - start);
      exec.for_each(keys * pairs, [&](i64 i) {
        const Token token = token_in_box(e, key_box, start + i / pairs);
        const i64 pair = i % pairs;
        load_fused_pair(e, e.k, head, token, pair, s.k + i / pairs * dim);
        const float* v = e.v + (head * e.tokens + token.index) * dim + 2 * pair;
        s.v[i / pairs * dim + 2 * pair] = v[0];
        s.v[i / pairs * dim + 2 * pair + 1] = v[1];
      });
      exec.for_each(queries * keys, [&](i64 i) {
        const float* q = s.q + i / keys * dim;
        const float* k = s.k + i % keys * dim;
        float dot = 0.0f;
        for (i64 c = 0; c < dim; ++c) dot += q[c] * k[c];
        s.weight[i] = dot * e.logit_scale;
      });
      exec.for_each(queries, [&](i64 q) {
        s.rescale[q] = absorb_logits(s.state[q], s.weight + q * keys, keys);
      });
      exec.for_each(queries * dim, [&](i64 i) {
        const i64 q = i / dim;
        float sum = s.acc[i] * s.rescale[q];
        for (i64 j = 0; j < keys; ++j) sum += s.weight[q * keys + j] * s.v[j * dim + i % dim];
        s.acc[i] = sum;
      });
    }
  }
  exec.for_each(queries * dim, [&](i64 i) {
    const Token token = token_in_box(e, query_box, first + i / dim);
    e.out[(head * e.tokens + token.index) * dim + i % dim] = s.acc[i] / s.state[i / dim].total;
  });
}

// Multiplies while the product stays within limit; returns 0 once it does not.
inline i64 bounded_product(i64 a, i64 b, i64 limit) { return a > limit / b ? 0 : a * b; }

// Each array is read only after the counts that bound it have been verified.
inline bsa_status check_request(const bsa_request* r) {
  if (r == nullptr) return BSA_NULL_POINTER;
  if (r->abi_version != BSA_ABI_VERSION) return BSA_ABI_VERSION_MISMATCH;
  if (r->struct_size != sizeof(bsa_request)) return BSA_STRUCT_SIZE_MISMATCH;
  const void* const pointers[] = {r->indptr, r->indices, r->block_token_offsets, r->q,
                                  r->k,      r->v,       r->q_weight,            r->q_bias,
                                  r->k_weight, r->k_bias, r->out};
  for (const void* pointer : pointers) {
    if (pointer == nullptr) return BSA_NULL_POINTER;
  }
  if (r->dtype != BSA_FP32) return BSA_UNSUPPORTED_DTYPE;
  if (r->norm_kind != BSA_RMS_NORM && r->norm_kind != BSA_LAYER_NORM) return BSA_BAD_NORM;
  if (r->norm_scope != BSA_PER_HEAD && r->norm_scope != BSA_ACROSS_HEADS) return BSA_BAD_NORM;
  if (r->head_count < 1) return BSA_BAD_HEAD_LAYOUT;
  if (r->head_dim < 2 || r->head_dim > kMaxHeadDim) return BSA_BAD_HEAD_LAYOUT;

  i64 remaining = r->head_dim;
  for (const i64 size : r->rope_split) {
    if (size < 2 || size % 2 != 0 || size > remaining) return BSA_BAD_ROPE_SPLIT;
    remaining -= size;
  }
  if (remaining != 0) return BSA_BAD_ROPE_SPLIT;
  if (!(r->rope_theta > 0.0) || !std::isfinite(r->rope_theta)) return BSA_BAD_ROPE_THETA;

  // Byte counts of every buffer must fit in a signed 64-bit integer.
  const i64 limit = INT64_MAX / static_cast<i64>(2 * sizeof(double));
  i64 elements = r->head_dim;
  i64 block_count = 1;
  i64 blocks[3] = {};
  for (int axis = 0; axis < 3; ++axis) {
    if (r->grid[axis] < 1 || r->block_shape[axis] < 1) return BSA_BAD_GRID;
    elements = bounded_product(elements, r->grid[axis], limit);
    if (elements == 0) return BSA_SIZE_OVERFLOW;
    blocks[axis] = ceil_div(r->grid[axis], r->block_shape[axis]);
    block_count *= blocks[axis];
  }
  if (bounded_product(elements, r->head_count, limit) == 0) return BSA_SIZE_OVERFLOW;
  if (r->block_count != block_count) return BSA_BAD_BLOCK_COUNT;

  i64 offset = 0;
  for (i64 block = 0; block < block_count; ++block) {
    if (r->block_token_offsets[block] != offset) return BSA_BAD_TOKEN_OFFSETS;
    offset += box_tokens(block_box(r->grid, r->block_shape, blocks, block));
  }
  if (r->block_token_offsets[block_count] != offset) return BSA_BAD_TOKEN_OFFSETS;

  if (r->indptr[0] != 0) return BSA_INDPTR_BAD_START;
  for (i64 row = 0; row < block_count; ++row) {
    if (r->indptr[row + 1] < r->indptr[row]) return BSA_INDPTR_NOT_MONOTONE;
  }
  if (r->indptr[block_count] != r->nnz) return BSA_INDPTR_NNZ_MISMATCH;
  for (i64 row = 0; row < block_count; ++row) {
    // A row without keys has no softmax.
    if (r->indptr[row + 1] == r->indptr[row]) return BSA_EMPTY_ROW;
    i64 previous = -1;
    for (i64 entry = r->indptr[row]; entry < r->indptr[row + 1]; ++entry) {
      const i64 column = r->indices[entry];
      if (column < 0 || column >= block_count) return BSA_INDEX_OUT_OF_RANGE;
      if (column <= previous) return BSA_ROW_NOT_SORTED;
      previous = column;
    }
  }
  return BSA_OK;
}

// View of a checked request; the RoPE table and norm statistics are not set.
inline EngineView make_view(const bsa_request& r) {
  EngineView e{};
  e.indptr = r.indptr;
  e.indices = r.indices;
  e.q = {r.q, r.q_weight, r.q_bias, nullptr};
  e.k = {r.k, r.k_weight, r.k_bias, nullptr};
  e.v = r.v;
  e.out = r.out;
  e.tokens = 1;
  i64 start = 0;
  for (int axis = 0; axis < 3; ++axis) {
    e.grid[axis] = r.grid[axis];
    e.block_shape[axis] = r.block_shape[axis];
    e.blocks[axis] = ceil_div(r.grid[axis], r.block_shape[axis]);
    e.rope_split[axis] = r.rope_split[axis];
    e.rope_start[axis] = start;
    start += r.grid[axis] * r.rope_split[axis];
    e.tokens *= r.grid[axis];
  }
  e.heads = r.head_count;
  e.dim = r.head_dim;
  e.block_count = r.block_count;
  e.logit_scale = static_cast<float>(1.0 / std::sqrt(double(r.head_dim)));
  e.centered = r.norm_kind == BSA_LAYER_NORM;
  e.across_heads = r.norm_scope == BSA_ACROSS_HEADS;
  return e;
}

inline i64 rope_table_size(const EngineView& e) {
  return e.rope_start[2] + e.grid[2] * e.rope_split[2];
}

// Angles are formed in FP64 and their cosine and sine rounded to FP32.
inline void fill_rope_table(const EngineView& e, double theta, float* table) {
  for (int axis = 0; axis < 3; ++axis) {
    float* cursor = table + e.rope_start[axis];
    for (i64 position = 0; position < e.grid[axis]; ++position) {
      for (i64 c = 0; c < e.rope_split[axis]; c += 2) {
        const double angle = position * std::pow(theta, -double(c) / e.rope_split[axis]);
        *cursor++ = static_cast<float>(std::cos(angle));
        *cursor++ = static_cast<float>(std::sin(angle));
      }
    }
  }
}

}  // namespace bsa
