/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Host launch wrappers for the dependency-free MUSA kernels.  All checks are
 * explicit and non-empty operations remain device-resident until the caller
 * synchronizes its stream.
 */
#include "backend.h"
#include "compat.h"
#include "kernels.h"

#include <musa_runtime.h>

#include <cstdint>
#include <limits>

namespace {

using morpheus::musa::Status;

constexpr std::int64_t kBlockSize = static_cast<std::int64_t>(morpheus::musa::detail::kBlockSize);

bool valid_stream(void* stream)
{
    return stream != nullptr;
}

bool valid_count(std::int64_t count)
{
    return count >= 0 && count <= static_cast<std::int64_t>(std::numeric_limits<unsigned int>::max()) * kBlockSize;
}

unsigned int blocks_for(std::int64_t count)
{
    return static_cast<unsigned int>((count + kBlockSize - 1) / kBlockSize);
}

Status launch_status()
{
    return musaGetLastError() == musaSuccess ? Status::kOk : Status::kLaunchFailure;
}

}  // namespace

namespace morpheus::musa {

const char* status_name(Status status)
{
    switch (status)
    {
    case Status::kOk: return "ok";
    case Status::kInvalidInput: return "invalid_input";
    case Status::kLaunchFailure: return "launch_failure";
    }
    return "unknown";
}

Status threshold_f32_native(const float* input,
                            bool* output,
                            std::int64_t rows,
                            std::int64_t cols,
                            std::int64_t stride,
                            float threshold,
                            void* stream)
{
    if (!valid_stream(stream) || rows < 0 || cols < 0 || stride < cols ||
        (cols != 0 && rows > (std::numeric_limits<std::int64_t>::max)() / cols) ||
        !valid_count(rows * cols) || (rows * cols > 0 && (input == nullptr || output == nullptr)))
    {
        return Status::kInvalidInput;
    }
    if (rows == 0 || cols == 0)
    {
        return Status::kOk;
    }
    detail::threshold_kernel<<<blocks_for(rows * cols), detail::kBlockSize, 0, static_cast<musaStream_t>(stream)>>>(
        input, output, rows, cols, stride, threshold);
    return launch_status();
}

Status logits_f32(const float* input, float* output, std::int64_t count, void* stream)
{
    if (!valid_stream(stream) || !valid_count(count) || (count > 0 && (input == nullptr || output == nullptr)))
    {
        return Status::kInvalidInput;
    }
    if (count == 0)
    {
        return Status::kOk;
    }
    detail::logits_kernel<<<blocks_for(count), detail::kBlockSize, 0, static_cast<musaStream_t>(stream)>>>(
        input, output, count);
    return launch_status();
}

Status transpose_f32(const float* input,
                     float* output,
                     std::int64_t rows,
                     std::int64_t cols,
                     std::int64_t input_stride,
                     void* stream)
{
    if (!valid_stream(stream) || rows < 0 || cols < 0 || input_stride < cols ||
        (cols != 0 && rows > (std::numeric_limits<std::int64_t>::max)() / cols) ||
        !valid_count(rows * cols) || (rows * cols > 0 && (input == nullptr || output == nullptr)))
    {
        return Status::kInvalidInput;
    }
    if (rows == 0 || cols == 0)
    {
        return Status::kOk;
    }
    detail::transpose_kernel<<<blocks_for(rows * cols), detail::kBlockSize, 0, static_cast<musaStream_t>(stream)>>>(
        input, output, rows, cols, input_stride);
    return launch_status();
}

Status create_seq_ids_i32(std::int32_t* output,
                          std::int64_t rows,
                          std::int32_t feature_length,
                          std::int32_t start_index,
                          void* stream)
{
    if (!valid_stream(stream) || rows < 0 || !valid_count(rows) || (rows > 0 && output == nullptr))
    {
        return Status::kInvalidInput;
    }
    if (rows == 0)
    {
        return Status::kOk;
    }
    detail::create_seq_ids_kernel<<<blocks_for(rows), detail::kBlockSize, 0, static_cast<musaStream_t>(stream)>>>(
        output, rows, feature_length, start_index);
    return launch_status();
}

Status offset_seq_ids_i32(std::int32_t* input, std::int64_t rows, std::int32_t offset, void* stream)
{
    if (!valid_stream(stream) || rows < 0 || !valid_count(rows) || (rows > 0 && input == nullptr))
    {
        return Status::kInvalidInput;
    }
    if (rows == 0)
    {
        return Status::kOk;
    }
    detail::offset_seq_ids_kernel<<<blocks_for(rows), detail::kBlockSize, 0, static_cast<musaStream_t>(stream)>>>(
        input, rows, offset);
    return launch_status();
}

Status reduce_max_f32(const float* input,
                      float* output,
                      const std::int32_t* seq_ids,
                      std::int64_t input_rows,
                      std::int64_t output_rows,
                      std::int64_t cols,
                      std::int64_t input_stride,
                      std::int64_t output_stride,
                      std::int32_t base_seq_id,
                      void* stream)
{
    if (!valid_stream(stream) || input_rows < 0 || output_rows < 0 || cols < 0 || input_stride < cols ||
        output_stride < cols || (cols != 0 && output_rows > (std::numeric_limits<std::int64_t>::max)() / cols) ||
        (cols != 0 && input_rows > (std::numeric_limits<std::int64_t>::max)() / cols) ||
        !valid_count(output_rows * cols) ||
        (input_rows > 0 && (input == nullptr || seq_ids == nullptr)) ||
        (output_rows * cols > 0 && output == nullptr))
    {
        return Status::kInvalidInput;
    }
    if (input_rows == 0 || output_rows == 0 || cols == 0)
    {
        return Status::kOk;
    }
    detail::reduce_max_kernel<<<blocks_for(output_rows * cols), detail::kBlockSize, 0,
                                static_cast<musaStream_t>(stream)>>>(input,
                                                                       output,
                                                                       seq_ids,
                                                                       input_rows,
                                                                       output_rows,
                                                                       cols,
                                                                       input_stride,
                                                                       output_stride,
                                                                       base_seq_id);
    return launch_status();
}

Status packet_sizes_to_offsets(const std::uint32_t* sizes,
                               std::int32_t packet_count,
                               std::int32_t* offsets,
                               void* stream)
{
    if (!valid_stream(stream) || packet_count < 0 || (packet_count > 0 && (sizes == nullptr || offsets == nullptr)))
    {
        return Status::kInvalidInput;
    }
    if (packet_count == 0)
    {
        if (offsets != nullptr)
        {
            musaError_t error = musaMemsetAsync(offsets, 0, sizeof(std::int32_t), static_cast<musaStream_t>(stream));
            return error == musaSuccess ? Status::kOk : Status::kLaunchFailure;
        }
        return Status::kOk;
    }
    detail::sizes_to_offsets_kernel<<<1, 1, 0, static_cast<musaStream_t>(stream)>>>(sizes, packet_count, offsets);
    return launch_status();
}

Status packet_gather_payload(const std::uintptr_t* packets,
                             const std::uint32_t* header_sizes,
                             const std::uint32_t* payload_sizes,
                             const std::int32_t* offsets,
                             std::int32_t packet_count,
                             std::uint8_t* output,
                             void* stream)
{
    if (!valid_stream(stream) || packet_count < 0 ||
        (packet_count > 0 &&
         (packets == nullptr || header_sizes == nullptr || payload_sizes == nullptr || offsets == nullptr ||
          output == nullptr)))
    {
        return Status::kInvalidInput;
    }
    if (packet_count == 0)
    {
        return Status::kOk;
    }
    constexpr unsigned int kBytesPerBlock = 256;
    const dim3 threads(kBytesPerBlock, 1, 1);
    const dim3 blocks(static_cast<unsigned int>(packet_count), 8, 1);
    detail::gather_payload_kernel<<<blocks, threads, 0, static_cast<musaStream_t>(stream)>>>(
        packets, header_sizes, payload_sizes, offsets, packet_count, output);
    return launch_status();
}

Status packet_gather_src_ip(const std::uintptr_t* packets,
                            std::int32_t packet_count,
                            std::uint32_t* output,
                            void* stream)
{
    if (!valid_stream(stream) || packet_count < 0 || (packet_count > 0 && (packets == nullptr || output == nullptr)))
    {
        return Status::kInvalidInput;
    }
    if (packet_count == 0)
    {
        return Status::kOk;
    }
    detail::gather_src_ip_kernel<<<(static_cast<unsigned int>(packet_count) + detail::kBlockSize - 1) /
                                      detail::kBlockSize,
                                  detail::kBlockSize,
                                  0,
                                  static_cast<musaStream_t>(stream)>>>(packets, packet_count, output);
    return launch_status();
}

}  // namespace morpheus::musa
