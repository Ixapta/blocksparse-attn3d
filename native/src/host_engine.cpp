// Host implementation of the C ABI over attention_core.hpp.
//
// BSA_SELFCHECK adds a main() that runs valid and malformed requests on exactly
// sized heap buffers, _CUDA compares the device kernel with the host as well, and
// _SEEDED_OOB shortens one buffer so that the sanitizer must fire.
#include <bsa/abi.h>
#include <bsa/arch_traits.hpp>
#include <bsa/attention_core.hpp>

#include <cstddef>
#include <iterator>
#include <new>
#include <vector>

#if defined(BSA_SELFCHECK)
#include <cstdio>
#endif

namespace {

using bsa::i64;

struct ForwardExec {
  template <class Body>
  void for_each(i64 count, Body&& body) const {
    for (i64 i = 0; i < count; ++i) body(i);
  }
};

struct Prepared {
  bsa::EngineView view;
  std::vector<float> rope;
  std::vector<bsa::NormStat> q_stats, k_stats;

  explicit Prepared(const bsa_request& request)
      : view(bsa::make_view(request)),
        rope(bsa::rope_table_size(view)),
        q_stats(bsa::stat_count(view)),
        k_stats(q_stats.size()) {
    bsa::fill_rope_table(view, request.rope_theta, rope.data());
    for (i64 slot = 0; slot < bsa::stat_count(view); ++slot) {
      q_stats[slot] = bsa::norm_stat(view, view.q, slot);
      k_stats[slot] = bsa::norm_stat(view, view.k, slot);
    }
    view.rope = rope.data();
    view.q.stats = q_stats.data();
    view.k.stats = k_stats.data();
  }
};

template <class Exec>
void attend_all(const Exec& exec, const bsa::EngineView& view) {
  bsa::TileScratch scratch;
  for (i64 head = 0; head < view.heads; ++head) {
    for (i64 row = 0; row < view.block_count; ++row) {
      const i64 queries = bsa::box_tokens(bsa::block_box(view, row));
      for (i64 first = 0; first < queries; first += bsa::kQueryTile) {
        bsa::attend_tile(exec, view, scratch, head, row, first);
      }
    }
  }
}

// Allocation failure must not unwind through the C ABI.
template <class Body>
std::int32_t with_checked_view(const bsa_request* request, Body&& body) {
  const bsa_status status = bsa::check_request(request);
  if (status != BSA_OK) return status;
  try {
    const Prepared prepared(*request);
    body(prepared.view);
  } catch (const std::bad_alloc&) {
    return BSA_OUT_OF_MEMORY;
  }
  return BSA_OK;
}

template <class Exec>
std::int32_t run_attention(const Exec& exec, const bsa_request* request) {
  return with_checked_view(request,
                           [&](const bsa::EngineView& view) { attend_all(exec, view); });
}

}  // namespace

std::uint32_t bsa_abi_version(void) { return BSA_ABI_VERSION; }

std::uint64_t bsa_request_size(void) { return sizeof(bsa_request); }

const bsa_field_layout* bsa_request_layout(std::uint64_t* count) {
  static constexpr bsa_field_layout kLayout[] = {
#define BSA_EXPORT_FIELD(type, name, extent) \
  {#name, offsetof(bsa_request, name), sizeof(bsa_request::name)},
      BSA_REQUEST_FIELDS(BSA_EXPORT_FIELD)
#undef BSA_EXPORT_FIELD
  };
  *count = std::size(kLayout);
  return kLayout;
}

std::int32_t bsa_arch_traits(std::int32_t arch, std::int32_t* mma_path, std::int32_t* quant_modes) {
  const bsa::ArchTraits* traits = bsa::find_arch(arch);
  if (traits == nullptr) return BSA_UNKNOWN_SELECTOR;
  *mma_path = static_cast<std::int32_t>(traits->mma_path);
  *quant_modes = traits->quant_modes;
  return BSA_OK;
}

std::int32_t bsa_host_attention(const bsa_request* request) {
  return run_attention(ForwardExec{}, request);
}

std::int32_t bsa_host_prologue(const bsa_request* request, float* fused_q, float* fused_k) {
  if (fused_q == nullptr || fused_k == nullptr) return BSA_NULL_POINTER;
  return with_checked_view(request, [&](const bsa::EngineView& view) {
    const bsa::BlockBox whole{{0, 0, 0}, {view.grid[0], view.grid[1], view.grid[2]}};
    const i64 pairs = view.dim / 2;
    for (i64 i = 0; i < view.heads * view.tokens * pairs; ++i) {
      const i64 row = i / pairs, head = row / view.tokens;
      const bsa::Token token = bsa::token_in_box(view, whole, row % view.tokens);
      bsa::load_fused_pair(view, view.q, head, token, i % pairs, fused_q + row * view.dim);
      bsa::load_fused_pair(view, view.k, head, token, i % pairs, fused_k + row * view.dim);
    }
  });
}

#if defined(BSA_SELFCHECK)

namespace {

// Shows that the items of a phase do not depend on their order, as threads require.
struct ReverseExec {
  template <class Body>
  void for_each(i64 count, Body&& body) const {
    while (count > 0) body(--count);
  }
};

// A 3x5x7 grid in 2x2x4 blocks: 2x3x2 blocks, partial on every axis.
struct Fixture {
  std::vector<i64> indptr{0}, indices, offsets{0};
  std::vector<float> q, k, v, weight, bias, out;
  bsa_request request{};

  Fixture(std::int32_t kind, std::int32_t scope) {
    constexpr i64 kHeads = 2, kDim = 12, kTokens = 3 * 5 * 7, kBlocks = 2 * 3 * 2;
    constexpr i64 kGrid[] = {3, 5, 7}, kShape[] = {2, 2, 4}, kBlockGrid[] = {2, 3, 2};
    for (i64 row = 0; row < kBlocks; ++row) {
      for (i64 column = row % 3; column < kBlocks; column += 3) indices.push_back(column);
      indptr.push_back(indices.size());
      const bsa::BlockBox box = bsa::block_box(kGrid, kShape, kBlockGrid, row);
      offsets.push_back(offsets.back() + bsa::box_tokens(box));
    }
    for (i64 i = 0; i < kHeads * kTokens * kDim; ++i) {
      q.push_back((i * 37 % 101) / 50.0f - 1.0f);
      k.push_back((i * 53 % 103) / 51.0f - 1.0f);
      v.push_back((i % kDim) / 64.0f);  // constant over tokens
    }
    weight.assign(kHeads * kDim, 1.25f);
    bias.assign(kHeads * kDim, 0.125f);
    out.assign(q.size(), -1.0f);
#if defined(BSA_SELFCHECK_SEEDED_OOB)
    k = std::vector<float>(k.begin(), k.end() - kDim);
#endif
    request = {BSA_ABI_VERSION, sizeof(bsa_request), {3, 5, 7}, {2, 2, 4}, {4, 4, 4}, kBlocks,
               indptr.back(), kHeads, kDim, 100.0, kind, scope, BSA_FP32, indptr.data(),
               indices.data(), offsets.data(), q.data(), k.data(), v.data(), weight.data(),
               bias.data(), weight.data(), bias.data(), out.data()};
  }
};

int report(bool passed, const char* what, int detail) {
  if (!passed) std::fprintf(stderr, "self-check failed: %s (%d)\n", what, detail);
  return passed ? 0 : 1;
}

// Written so that a NaN on either side fails.
bool within(const std::vector<float>& a, const std::vector<float>& b, float bound) {
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!(std::fabs(a[i] - b[i]) <= bound)) return false;
  }
  return a.size() == b.size();
}

int check_valid(std::int32_t kind, std::int32_t scope) {
  Fixture fixture(kind, scope);
  int failures = report(bsa_host_attention(&fixture.request) == BSA_OK, "valid request", kind);
  const std::vector<float> forward = fixture.out;
  // V does not vary over tokens, so normalized weights must reproduce it.
  failures += report(within(forward, fixture.v, 1e-6f), "weights sum to one", scope);
  run_attention(ReverseExec{}, &fixture.request);
  failures += report(fixture.out == forward, "phase items are independent", scope);
#if defined(BSA_SELFCHECK_CUDA)
  const int status = bsa_cuda_attention(&fixture.request, BSA_PATH_GENERIC);
  failures += report(status == BSA_OK, "device execution", status);
  failures += report(within(fixture.out, forward, 1e-5f), "device parity", scope);
#endif
  return failures;
}

int check_malformed() {
  struct Case {
    bsa_status expected;
    void (*corrupt)(Fixture&, bsa_request&);
  };
#define BSA_CASE(status, corrupt) \
  {BSA_##status, []([[maybe_unused]] Fixture& f, [[maybe_unused]] bsa_request& r) { corrupt; }}
  const Case cases[] = {
      BSA_CASE(NULL_POINTER, r.k = nullptr),
      BSA_CASE(ABI_VERSION_MISMATCH, r.abi_version += 1),
      BSA_CASE(STRUCT_SIZE_MISMATCH, r.struct_size -= 8),
      BSA_CASE(BAD_GRID, r.block_shape[1] = 0),
      BSA_CASE(BAD_HEAD_LAYOUT, r.head_dim = BSA_MAX_HEAD_DIM + 2),
      BSA_CASE(BAD_ROPE_SPLIT, r.rope_split[2] = 2),
      BSA_CASE(BAD_ROPE_THETA, r.rope_theta = NAN),
      BSA_CASE(BAD_NORM, r.norm_scope = 9),
      BSA_CASE(UNSUPPORTED_DTYPE, r.dtype = BSA_FP8),
      BSA_CASE(SIZE_OVERFLOW, r.grid[0] = INT64_MAX / 4),
      BSA_CASE(BAD_BLOCK_COUNT, r.block_count += 1),
      BSA_CASE(BAD_TOKEN_OFFSETS, f.offsets.back() += 1),
      BSA_CASE(INDPTR_BAD_START, f.indptr.front() = -1),
      BSA_CASE(INDPTR_NOT_MONOTONE, f.indptr[1] = INT64_MAX),
      BSA_CASE(INDPTR_NNZ_MISMATCH, f.indptr.back() += 1),
      BSA_CASE(EMPTY_ROW, f.indptr[1] = 0),
      BSA_CASE(INDEX_OUT_OF_RANGE, f.indices.back() = 12),
      BSA_CASE(INDEX_OUT_OF_RANGE, f.indices.front() = -1),
      BSA_CASE(ROW_NOT_SORTED, f.indices[1] = f.indices[0]),
  };
#undef BSA_CASE
  int failures = 0;
  for (const Case& item : cases) {
    Fixture fixture(BSA_RMS_NORM, BSA_PER_HEAD);
    const std::vector<float> untouched = fixture.out;
    item.corrupt(fixture, fixture.request);
    const int status = bsa_host_attention(&fixture.request);
    failures += report(status == item.expected, "malformed request status", status);
    failures += report(fixture.out == untouched, "malformed request wrote output", status);
  }
  return failures;
}

}  // namespace

int main() {
  int failures = check_malformed();
  for (const std::int32_t kind : {BSA_RMS_NORM, BSA_LAYER_NORM}) {
    for (const std::int32_t scope : {BSA_PER_HEAD, BSA_ACROSS_HEADS}) {
      failures += check_valid(kind, scope);
    }
  }
  if (failures == 0) std::puts("BSA_SELFCHECK_OK");
  return failures == 0 ? 0 : 1;
}

#endif  // BSA_SELFCHECK
