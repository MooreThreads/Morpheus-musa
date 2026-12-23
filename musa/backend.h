/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Dependency-free MUSA entry points for repository-owned Morpheus GPU
 * computations.  The API deliberately uses opaque streams and raw device
 * pointers so it can be compiled independently of RAPIDS, RMM, MatX, and
 * DOCA.  Callers own allocation and synchronization.
 */
#pragma once

#include <cstdint>

namespace morpheus::musa {

enum class Status : int
{
    kOk            = 0,
    kInvalidInput  = 1,
    kLaunchFailure = 2,
};

const char* status_name(Status status);

// Generic backend spelling avoids colliding with the established production
// morpheus::musa::threshold_f32 symbol in the Morpheus translation unit.
Status threshold_f32_native(const float* input,
                            bool* output,
                            std::int64_t rows,
                            std::int64_t cols,
                            std::int64_t stride,
                            float threshold,
                            void* stream);

Status logits_f32(const float* input, float* output, std::int64_t count, void* stream);

Status transpose_f32(const float* input,
                     float* output,
                     std::int64_t rows,
                     std::int64_t cols,
                     std::int64_t input_stride,
                     void* stream);

Status create_seq_ids_i32(std::int32_t* output,
                          std::int64_t rows,
                          std::int32_t feature_length,
                          std::int32_t start_index,
                          void* stream);

Status offset_seq_ids_i32(std::int32_t* input, std::int64_t rows, std::int32_t offset, void* stream);

Status reduce_max_f32(const float* input,
                      float* output,
                      const std::int32_t* seq_ids,
                      std::int64_t input_rows,
                      std::int64_t output_rows,
                      std::int64_t cols,
                      std::int64_t input_stride,
                      std::int64_t output_stride,
                      std::int32_t base_seq_id,
                      void* stream);

Status packet_sizes_to_offsets(const std::uint32_t* sizes,
                               std::int32_t packet_count,
                               std::int32_t* offsets,
                               void* stream);

Status packet_gather_payload(const std::uintptr_t* packets,
                             const std::uint32_t* header_sizes,
                             const std::uint32_t* payload_sizes,
                             const std::int32_t* offsets,
                             std::int32_t packet_count,
                             std::uint8_t* output,
                             void* stream);

Status packet_gather_src_ip(const std::uintptr_t* packets,
                            std::int32_t packet_count,
                            std::uint32_t* output,
                            void* stream);

}  // namespace morpheus::musa
