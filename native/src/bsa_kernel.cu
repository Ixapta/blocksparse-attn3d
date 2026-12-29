// CUDA kernel and launcher of the block-sparse attention engine.
//
// Arithmetic, CSR traversal and request checks come from attention_core.hpp, the
// source the host engine is verified with.  Implemented: the generic scalar FP32
// path, on every target.  The tensor-core path of a target, selected by its
// traits, reports a distinct NOT_IMPLEMENTED status.  Not yet run on a device.
#include <bsa/abi.h>
#include <bsa/arch_traits.hpp>
#include <bsa/attention_core.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <new>
#include <vector>

#if !defined(BSA_TARGET_ARCH)
#error "define BSA_TARGET_ARCH as 86, 89, 120, 90 or 100"
#endif

namespace {

using bsa::i64;

constexpr const bsa::ArchTraits* kTarget = bsa::find_arch(BSA_TARGET_ARCH);
static_assert(kTarget != nullptr, "BSA_TARGET_ARCH is not a supported architecture");
static_assert(i64{sizeof(bsa::TileScratch)} <= kTarget->static_shared_bytes,
              "tile scratch exceeds the static shared memory of the target");

constexpr std::int32_t kMmaStatus =
    BSA_WARP_MMA_NOT_IMPLEMENTED + static_cast<std::int32_t>(kTarget->mma_path);

constexpr int kThreads = 128;
constexpr i64 kMaxGridX = 2147483647, kMaxGridY = 65535;

// Strides phase items over the threads of a block and ends with a barrier.
struct ThreadExec {
  template <class Body>
  __device__ void for_each(i64 count, Body&& body) const {
    for (i64 i = threadIdx.x; i < count; i += blockDim.x) body(i);
    __syncthreads();
  }
};

__global__ void norm_stat_kernel(bsa::EngineView view, bsa::Operand operand, bsa::NormStat* stats,
                                 i64 count) {
  const i64 slot = i64{blockIdx.x} * blockDim.x + threadIdx.x;
  if (slot < count) stats[slot] = bsa::norm_stat(view, operand, slot);
}

// One block per (row, tile, head); only the retained key blocks of the row are read.
__global__ void attention_kernel(bsa::EngineView view, i64 tiles_per_row) {
  __shared__ bsa::TileScratch scratch;
  const i64 row = blockIdx.x / tiles_per_row;
  const i64 first = blockIdx.x % tiles_per_row * bsa::kQueryTile;
  if (first >= bsa::box_tokens(bsa::block_box(view, row))) return;  // partial block
  bsa::attend_tile(ThreadExec{}, view, scratch, blockIdx.y, row, first);
}

// Owns device allocations and remembers the first runtime error.
class DeviceArena {
 public:
  DeviceArena() = default;
  DeviceArena(DeviceArena&&) = delete;
  ~DeviceArena() {
    for (void* block : blocks_) cudaFree(block);
  }

  void check(cudaError_t error) {
    if (error_ == cudaSuccess) error_ = error;
  }
  bool ok() const { return error_ == cudaSuccess; }

  template <class T>
  T* allocate(i64 count) {
    void* block = nullptr;
    if (!ok()) return nullptr;
    check(cudaMalloc(&block, count * sizeof(T)));
    blocks_.push_back(block);  // freeing a null block is a no-op
    return static_cast<T*>(block);
  }

  template <class T>
  const T* upload(const T* source, i64 count) {
    T* target = allocate<T>(count);
    if (ok()) check(cudaMemcpy(target, source, count * sizeof(T), cudaMemcpyHostToDevice));
    return target;
  }

 private:
  std::vector<void*> blocks_;
  cudaError_t error_ = cudaSuccess;
};

bsa::Operand upload_operand(DeviceArena& arena, const bsa::EngineView& view,
                            const bsa::Operand& host) {
  const i64 affine = (view.across_heads ? view.heads : 1) * view.dim;
  bsa::Operand device{arena.upload(host.x, view.heads * view.tokens * view.dim),
                      arena.upload(host.weight, affine), arena.upload(host.bias, affine), nullptr};
  const i64 count = bsa::stat_count(view);
  bsa::NormStat* stats = arena.allocate<bsa::NormStat>(count);
  const i64 blocks = bsa::ceil_div(count, kThreads);
  if (blocks > kMaxGridX) arena.check(cudaErrorInvalidValue);
  if (arena.ok()) {
    norm_stat_kernel<<<blocks, kThreads>>>(view, device, stats, count);
    arena.check(cudaGetLastError());
  }
  device.stats = stats;
  return device;
}

bsa_status run_generic(const bsa_request& request) {
  bsa::EngineView view = bsa::make_view(request);
  std::vector<float> rope(bsa::rope_table_size(view));
  bsa::fill_rope_table(view, request.rope_theta, rope.data());
  // Block 0 is never smaller than another block.
  const i64 block_tokens = bsa::box_tokens(bsa::block_box(view, 0));
  const i64 tiles_per_row = bsa::ceil_div(block_tokens, bsa::kQueryTile);
  const i64 tile_count = view.block_count * tiles_per_row;
  if (tile_count > kMaxGridX || view.heads > kMaxGridY) return BSA_SIZE_OVERFLOW;

  DeviceArena arena;
  const i64 elements = view.heads * view.tokens * view.dim;
  view.indptr = arena.upload(request.indptr, view.block_count + 1);
  view.indices = arena.upload(request.indices, request.nnz);
  view.rope = arena.upload(rope.data(), rope.size());
  view.v = arena.upload(request.v, elements);
  view.out = arena.allocate<float>(elements);
  view.q = upload_operand(arena, view, view.q);
  view.k = upload_operand(arena, view, view.k);
  if (!arena.ok()) return BSA_DEVICE_ERROR;

  const dim3 blocks(tile_count, view.heads);
  attention_kernel<<<blocks, kThreads>>>(view, tiles_per_row);
  arena.check(cudaGetLastError());
  arena.check(cudaDeviceSynchronize());
  if (!arena.ok()) return BSA_DEVICE_ERROR;
  arena.check(cudaMemcpy(request.out, view.out, elements * sizeof(float), cudaMemcpyDeviceToHost));
  return arena.ok() ? BSA_OK : BSA_DEVICE_ERROR;
}

}  // namespace

std::int32_t bsa_cuda_attention(const bsa_request* request, std::int32_t path) {
  const bsa_status status = bsa::check_request(request);
  if (status != BSA_OK) return status;
  if (path == BSA_PATH_ARCH_MMA) return kMmaStatus;
  if (path != BSA_PATH_GENERIC) return BSA_UNKNOWN_SELECTOR;
  try {
    return run_generic(*request);
  } catch (const std::bad_alloc&) {
    return BSA_OUT_OF_MEMORY;
  }
}
