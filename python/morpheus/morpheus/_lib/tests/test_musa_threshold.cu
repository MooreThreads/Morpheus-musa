/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Focused MUSA parity test for the repository-owned AddScores threshold
 * operation.  This is intentionally a small standalone test: the full
 * Morpheus build requires RAPIDS libraries that are not available in the MUSA
 * image.
 */
#include "morpheus/utilities/musa_threshold.hpp"

#include <musa_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void check_musa(musaError_t status, const char* operation)
{
    if (status != musaSuccess)
    {
        std::fprintf(stderr, "FAIL %s: %s\n", operation, musaGetErrorString(status));
        std::exit(1);
    }
}

std::vector<unsigned char> oracle(
    const std::vector<float>& input, std::int64_t rows, std::int64_t cols, std::int64_t stride, float threshold)
{
    std::vector<unsigned char> expected(static_cast<std::size_t>(rows * cols));
    for (std::int64_t row = 0; row < rows; ++row)
    {
        for (std::int64_t col = 0; col < cols; ++col)
        {
            expected[static_cast<std::size_t>(row * cols + col)] =
                static_cast<unsigned char>(input[static_cast<std::size_t>(row * stride + col)] >= threshold);
        }
    }
    return expected;
}

bool run_case(const char* name,
              std::int64_t rows,
              std::int64_t cols,
              std::int64_t stride,
              float threshold,
              const std::vector<float>& values)
{
    const auto count          = rows * cols;
    const auto input_elements = std::max<std::int64_t>(1, rows * std::max<std::int64_t>(stride, 1));
    std::vector<float> host_input(static_cast<std::size_t>(input_elements), 12345.25F);
    for (std::int64_t row = 0; row < rows; ++row)
    {
        for (std::int64_t col = 0; col < cols; ++col)
        {
            host_input[static_cast<std::size_t>(row * stride + col)] =
                values[static_cast<std::size_t>(row * cols + col)];
        }
    }
    const auto original_input = host_input;
    const auto expected       = oracle(host_input, rows, cols, stride, threshold);

    float* device_input        = nullptr;
    bool* device_output        = nullptr;
    musaStream_t stream        = nullptr;
    const auto output_elements = static_cast<std::size_t>(std::max<std::int64_t>(3, count + 2));

    check_musa(musaStreamCreate(&stream), "musaStreamCreate");
    check_musa(musaMalloc(reinterpret_cast<void**>(&device_input), host_input.size() * sizeof(float)),
               "musaMalloc(input)");
    check_musa(musaMalloc(reinterpret_cast<void**>(&device_output), output_elements * sizeof(bool)),
               "musaMalloc(output)");
    check_musa(musaMemcpyAsync(
                   device_input, host_input.data(), host_input.size() * sizeof(float), musaMemcpyHostToDevice, stream),
               "musaMemcpyAsync(H2D)");
    check_musa(musaMemsetAsync(device_output, 0, output_elements * sizeof(bool), stream), "musaMemsetAsync(output)");

    const auto status = morpheus::musa::threshold_f32(
        device_input, device_output + 1, rows, cols, stride, threshold, static_cast<void*>(stream));
    if (status != morpheus::musa::ThresholdStatus::kOk)
    {
        std::fprintf(stderr, "FAIL %s: threshold_f32 returned %d\n", name, static_cast<int>(status));
        std::exit(1);
    }
    check_musa(musaStreamSynchronize(stream), "musaStreamSynchronize");

    std::vector<unsigned char> actual(static_cast<std::size_t>(count));
    std::vector<unsigned char> guarded(output_elements);
    check_musa(musaMemcpy(guarded.data(), device_output, output_elements * sizeof(bool), musaMemcpyDeviceToHost),
               "musaMemcpy(D2H output)");
    check_musa(musaMemcpy(host_input.data(), device_input, host_input.size() * sizeof(float), musaMemcpyDeviceToHost),
               "musaMemcpy(D2H input)");
    for (std::int64_t i = 0; i < count; ++i)
    {
        actual[static_cast<std::size_t>(i)] = guarded[static_cast<std::size_t>(i + 1)];
    }

    bool pass = actual == expected && guarded.front() == false &&
                guarded[static_cast<std::size_t>(count + 1)] == false && host_input == original_input;

    // Determinism: launch the same operation again and compare every element.
    check_musa(musaMemsetAsync(device_output, 0, output_elements * sizeof(bool), stream), "musaMemsetAsync(repeat)");
    if (morpheus::musa::threshold_f32(
            device_input, device_output + 1, rows, cols, stride, threshold, static_cast<void*>(stream)) !=
        morpheus::musa::ThresholdStatus::kOk)
    {
        pass = false;
    }
    check_musa(musaStreamSynchronize(stream), "musaStreamSynchronize(repeat)");
    std::vector<unsigned char> repeat(output_elements);
    check_musa(musaMemcpy(repeat.data(), device_output, output_elements * sizeof(bool), musaMemcpyDeviceToHost),
               "musaMemcpy(D2H repeat)");
    pass = pass && repeat == guarded;

    std::fprintf(stdout,
                 "%s %s rows=%lld cols=%lld stride=%lld\n",
                 pass ? "PASS" : "FAIL",
                 name,
                 static_cast<long long>(rows),
                 static_cast<long long>(cols),
                 static_cast<long long>(stride));

    check_musa(musaFree(device_input), "musaFree(input)");
    check_musa(musaFree(device_output), "musaFree(output)");
    check_musa(musaStreamDestroy(stream), "musaStreamDestroy");
    return pass;
}

bool invalid_input_cases()
{
    float* device_input = nullptr;
    bool* device_output = nullptr;
    musaStream_t stream = nullptr;
    check_musa(musaStreamCreate(&stream), "musaStreamCreate(invalid)");
    check_musa(musaMalloc(reinterpret_cast<void**>(&device_input), sizeof(float)), "musaMalloc(invalid input)");
    check_musa(musaMalloc(reinterpret_cast<void**>(&device_output), sizeof(bool)), "musaMalloc(invalid output)");

    const auto null_output =
        morpheus::musa::threshold_f32(device_input, nullptr, 1, 1, 1, 0.0F, static_cast<void*>(stream));
    const auto bad_stride =
        morpheus::musa::threshold_f32(device_input, device_output, 1, 2, 1, 0.0F, static_cast<void*>(stream));
    const auto bad_rows =
        morpheus::musa::threshold_f32(device_input, device_output, -1, 1, 1, 0.0F, static_cast<void*>(stream));
    const auto null_stream = morpheus::musa::threshold_f32(device_input, device_output, 1, 1, 1, 0.0F, nullptr);
    const bool pass        = null_output == morpheus::musa::ThresholdStatus::kInvalidInput &&
                      bad_stride == morpheus::musa::ThresholdStatus::kInvalidInput &&
                      bad_rows == morpheus::musa::ThresholdStatus::kInvalidInput &&
                      null_stream == morpheus::musa::ThresholdStatus::kInvalidInput;
    std::fprintf(stdout, "%s invalid_inputs\n", pass ? "PASS" : "FAIL");

    check_musa(musaFree(device_input), "musaFree(invalid input)");
    check_musa(musaFree(device_output), "musaFree(invalid output)");
    check_musa(musaStreamDestroy(stream), "musaStreamDestroy(invalid)");
    return pass;
}

}  // namespace

int main()
{
    int logical_device = -1;
    check_musa(musaGetDevice(&logical_device), "musaGetDevice");
    if (logical_device != 0)
    {
        std::fprintf(stderr, "FAIL inherited logical device is %d, expected 0\n", logical_device);
        return 1;
    }
    musaDeviceProp properties{};
    check_musa(musaGetDeviceProperties(&properties, logical_device), "musaGetDeviceProperties");
    std::fprintf(stdout, "musa_device logical=%d name=%s cpu_fallback=0\n", logical_device, properties.name);

    bool pass = true;
    pass      = run_case("nominal", 2, 3, 3, 0.5F, {-1.0F, 0.5F, 1.0F, 0.49F, 0.51F, 2.0F}) && pass;
    pass      = run_case("empty_rows", 0, 3, 3, 0.5F, {}) && pass;
    pass      = run_case("zero_columns", 3, 0, 2, 0.5F, {}) && pass;
    std::vector<float> odd(3 * 257);
    for (std::size_t i = 0; i < odd.size(); ++i)
    {
        odd[i] = (static_cast<int>(i % 11) - 5) * 0.25F;
    }
    pass = run_case("odd_tail", 3, 257, 261, 0.0F, odd) && pass;
    pass = invalid_input_cases() && pass;

    std::fprintf(stdout, "MUSA_THRESHOLD_RESULT %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
