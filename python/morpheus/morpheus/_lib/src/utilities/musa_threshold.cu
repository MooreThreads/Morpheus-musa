/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Repository-owned MUSA implementation of the threshold operation used by
 * Morpheus AddScoresStageBase through MatxUtil::threshold.
 */
#include "morpheus/utilities/musa_threshold.hpp"

#include <musa_runtime.h>

#include <cstdint>
#include <limits>

namespace {

__global__ void threshold_kernel(
    const float* input, bool* output, std::int64_t rows, std::int64_t cols, std::int64_t stride, float threshold)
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

}  // namespace

namespace morpheus::musa {

ThresholdStatus threshold_f32(const float* input,
                              bool* output,
                              std::int64_t rows,
                              std::int64_t cols,
                              std::int64_t stride,
                              float threshold,
                              void* stream)
{
    if (input == nullptr || output == nullptr || rows < 0 || cols < 0 || stride < cols || stream == nullptr)
    {
        return ThresholdStatus::kInvalidInput;
    }
    if (cols != 0 && rows > (std::numeric_limits<std::int64_t>::max)() / cols)
    {
        return ThresholdStatus::kInvalidInput;
    }
    if (rows == 0 || cols == 0)
    {
        return ThresholdStatus::kOk;
    }

    constexpr unsigned int block_size = 256;
    const auto count                  = rows * cols;
    const auto blocks                 = static_cast<unsigned int>((count + block_size - 1) / block_size);
    threshold_kernel<<<blocks, block_size, 0, static_cast<musaStream_t>(stream)>>>(
        input, output, rows, cols, stride, threshold);
    return musaGetLastError() == musaSuccess ? ThresholdStatus::kOk : ThresholdStatus::kInvalidInput;
}

}  // namespace morpheus::musa
