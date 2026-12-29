// Tensor-core capabilities of the five supported targets.
//
// Documentation: PTX ISA, "Target ISA Notes" of mma.sync, wgmma.mma_async and
// tcgen05.mma.  Section numbers are omitted: the document could not be opened
// while this table was written.
//
// Evidence: one-instruction PTX probes given to ptxas 13.0.88 for each target.
//   mma.sync f16, s8   accepted by all five
//   mma.sync e4m3      rejected by sm_86 ("requires .target sm_89 or higher")
//   wgmma, tcgen05     accepted by sm_90a only and by sm_100a only
//   static .shared     48 KiB on sm_86, sm_89, sm_120; 227 KiB on sm_90a, sm_100a
#pragma once

#include <cstdint>

namespace bsa {

enum class MmaPath : std::int32_t { kWarpSync = 0, kWgmma = 1, kTcgen05 = 2 };

inline constexpr std::int32_t kQuantInt8 = 1;
inline constexpr std::int32_t kQuantFp8 = 2;

struct ArchTraits {
  std::int32_t arch;
  MmaPath mma_path;
  std::int32_t quant_modes;
  std::int64_t static_shared_bytes;
};

inline constexpr ArchTraits kArchTraits[] = {
    {86, MmaPath::kWarpSync, kQuantInt8, 49152},
    {89, MmaPath::kWarpSync, kQuantInt8 | kQuantFp8, 49152},
    {120, MmaPath::kWarpSync, kQuantInt8 | kQuantFp8, 49152},
    {90, MmaPath::kWgmma, kQuantInt8 | kQuantFp8, 232448},
    {100, MmaPath::kTcgen05, kQuantInt8 | kQuantFp8, 232448},
};

constexpr const ArchTraits* find_arch(std::int32_t arch) {
  for (const ArchTraits& traits : kArchTraits) {
    if (traits.arch == arch) return &traits;
  }
  return nullptr;
}

constexpr bool path_is_exclusive_to(MmaPath path, std::int32_t arch) {
  for (const ArchTraits& traits : kArchTraits) {
    if ((traits.mma_path == path) != (traits.arch == arch)) return false;
  }
  return true;
}

static_assert(find_arch(86)->quant_modes == kQuantInt8, "sm_86 has no FP8 tensor-core MMA");
static_assert(path_is_exclusive_to(MmaPath::kWgmma, 90), "WGMMA belongs to sm_90a only");
static_assert(path_is_exclusive_to(MmaPath::kTcgen05, 100), "tcgen05 belongs to sm_100a only");

}  // namespace bsa
