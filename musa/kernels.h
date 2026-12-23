/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstdint>

namespace morpheus::musa::detail {

constexpr unsigned int kBlockSize = 256;

__global__ void threshold_kernel(const float*, bool*, std::int64_t, std::int64_t, std::int64_t, float);
__global__ void logits_kernel(const float*, float*, std::int64_t);
__global__ void transpose_kernel(const float*, float*, std::int64_t, std::int64_t, std::int64_t);
__global__ void create_seq_ids_kernel(std::int32_t*, std::int64_t, std::int32_t, std::int32_t);
__global__ void offset_seq_ids_kernel(std::int32_t*, std::int64_t, std::int32_t);
__global__ void reduce_max_kernel(const float*,
                                  float*,
                                  const std::int32_t*,
                                  std::int64_t,
                                  std::int64_t,
                                  std::int64_t,
                                  std::int64_t,
                                  std::int64_t,
                                  std::int32_t);
__global__ void sizes_to_offsets_kernel(const std::uint32_t*, std::int32_t, std::int32_t*);
__global__ void gather_payload_kernel(const std::uintptr_t*,
                                      const std::uint32_t*,
                                      const std::uint32_t*,
                                      const std::int32_t*,
                                      std::int32_t,
                                      std::uint8_t*);
__global__ void gather_src_ip_kernel(const std::uintptr_t*, std::int32_t, std::uint32_t*);

}  // namespace morpheus::musa::detail
