/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Narrow MUSA backend for the repository-owned probability threshold slice.
 */
#pragma once

#include <cstdint>

// Keep the production-facing header independent of MUSA headers.  The stream
// is an opaque handle here; the implementation validates and uses it as a
// musaStream_t.  This lets the CUDA build keep its existing dependency graph.
namespace morpheus::musa {

enum class ThresholdStatus : int
{
    kOk           = 0,
    kInvalidInput = 1
};

/**
 * Threshold a row-major float32 matrix on a MUSA stream.
 *
 * `input` and `output` must be device pointers.  `stride` is measured in
 * float elements and may be larger than `cols`; output is contiguous with
 * `rows * cols` bool elements.  No host fallback is performed.
 */
ThresholdStatus threshold_f32(const float* input,
                              bool* output,
                              std::int64_t rows,
                              std::int64_t cols,
                              std::int64_t stride,
                              float threshold,
                              void* stream);

}  // namespace morpheus::musa
