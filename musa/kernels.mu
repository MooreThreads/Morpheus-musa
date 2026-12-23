/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Native MUSA kernels corresponding to the repository-owned MatX utility and
 * DOCA conversion computational contracts.  Kernels use only raw pointers;
 * no CPU fallback or host-side computation is performed for non-empty work.
 */
#include "backend.h"
#include "kernels.h"

#include <musa_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace morpheus::musa::detail {

__global__ void threshold_kernel(const float* input,
                                 bool* output,
                                 std::int64_t rows,
                                 std::int64_t cols,
                                 std::int64_t stride,
                                 float threshold)
{
    const auto element = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto count   = rows * cols;
    if (element >= count)
    {
        return;
    }
    const auto row  = element / cols;
    const auto col  = element - row * cols;
    output[element] = input[row * stride + col] >= threshold;
}

__global__ void logits_kernel(const float* input, float* output, std::int64_t count)
{
    const auto element = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (element < count)
    {
        const float value = input[element];
        output[element]   = 1.0F / (1.0F + expf(-value));
    }
}

__global__ void transpose_kernel(const float* input,
                                 float* output,
                                 std::int64_t rows,
                                 std::int64_t cols,
                                 std::int64_t input_stride)
{
    const auto element = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto count   = rows * cols;
    if (element < count)
    {
        const auto row       = element / cols;
        const auto col       = element - row * cols;
        output[col * rows + row] = input[row * input_stride + col];
    }
}

__global__ void create_seq_ids_kernel(std::int32_t* output,
                                      std::int64_t rows,
                                      std::int32_t feature_length,
                                      std::int32_t start_index)
{
    const auto row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rows)
    {
        output[row * 3 + 0] = start_index + static_cast<std::int32_t>(row);
        output[row * 3 + 1] = 0;
        output[row * 3 + 2] = feature_length - 1;
    }
}

__global__ void offset_seq_ids_kernel(std::int32_t* input, std::int64_t rows, std::int32_t offset)
{
    const auto row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rows)
    {
        input[row * 3] += offset;
    }
}

__global__ void reduce_max_kernel(const float* input,
                                  float* output,
                                  const std::int32_t* seq_ids,
                                  std::int64_t input_rows,
                                  std::int64_t output_rows,
                                  std::int64_t cols,
                                  std::int64_t input_stride,
                                  std::int64_t output_stride,
                                  std::int32_t base_seq_id)
{
    const auto element = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto count   = output_rows * cols;
    if (element >= count)
    {
        return;
    }
    const auto output_row = element / cols;
    const auto col        = element - output_row * cols;
    float maximum         = -std::numeric_limits<float>::infinity();
    for (std::int64_t row = 0; row < input_rows; ++row)
    {
        if (seq_ids[row] - base_seq_id == output_row)
        {
            const float value = input[row * input_stride + col];
            maximum            = value > maximum ? value : maximum;
        }
    }
    output[output_row * output_stride + col] = maximum;
}

__global__ void sizes_to_offsets_kernel(const std::uint32_t* sizes,
                                        std::int32_t packet_count,
                                        std::int32_t* offsets)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        std::int32_t total = 0;
        offsets[0]         = 0;
        for (std::int32_t i = 0; i < packet_count; ++i)
        {
            // The host validates the count; reject overflow at the API level.
            total += static_cast<std::int32_t>(sizes[i]);
            offsets[i + 1] = total;
        }
    }
}

__global__ void gather_payload_kernel(const std::uintptr_t* packets,
                                      const std::uint32_t* header_sizes,
                                      const std::uint32_t* payload_sizes,
                                      const std::int32_t* offsets,
                                      std::int32_t packet_count,
                                      std::uint8_t* output)
{
    const auto packet = static_cast<std::int32_t>(blockIdx.x);
    if (packet >= packet_count)
    {
        return;
    }
    const auto payload_size = payload_sizes[packet];
    const auto byte         = static_cast<std::uint32_t>(threadIdx.x) + blockDim.x * blockIdx.y;
    if (byte < payload_size)
    {
        const auto* source = reinterpret_cast<const std::uint8_t*>(packets[packet] + header_sizes[packet]);
        output[offsets[packet] + byte] = source[byte];
    }
}

__global__ void gather_src_ip_kernel(const std::uintptr_t* packets,
                                     std::int32_t packet_count,
                                     std::uint32_t* output)
{
    const auto packet = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (packet < packet_count)
    {
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(packets[packet]);
        // Ethernet(6) + IPv4 source address starts at byte 26, matching
        // morpheus::doca::ip_to_int32 (network-order bytes become host uint32).
        const std::uint32_t address = (static_cast<std::uint32_t>(bytes[26]) << 24) |
                                      (static_cast<std::uint32_t>(bytes[27]) << 16) |
                                      (static_cast<std::uint32_t>(bytes[28]) << 8) |
                                      static_cast<std::uint32_t>(bytes[29]);
        output[packet] = address;
    }
}

}  // namespace morpheus::musa::detail
