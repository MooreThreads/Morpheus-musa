/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Device regression for the repository-owned MUSA MatX/DOCA computational
 * slices.  Every non-empty result is produced by a MUSA kernel and checked
 * against an independent host oracle after an explicit stream synchronize.
 */
#include "musa/backend.h"

#include <musa_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using morpheus::musa::Status;

void check_musa(musaError_t status, const char* operation)
{
    if (status != musaSuccess)
    {
        std::fprintf(stderr, "FAIL %s: %s\n", operation, musaGetErrorString(status));
        std::exit(2);
    }
}

void check_status(Status status, const char* operation)
{
    if (status != Status::kOk)
    {
        std::fprintf(stderr, "FAIL %s: %s\n", operation, morpheus::musa::status_name(status));
        std::exit(2);
    }
}

template <typename T>
T* device_alloc(std::size_t count)
{
    T* pointer = nullptr;
    check_musa(musaMalloc(reinterpret_cast<void**>(&pointer), std::max<std::size_t>(count, 1) * sizeof(T)),
               "musaMalloc");
    return pointer;
}

template <typename T>
void copy_to_device(T* destination, const std::vector<T>& source, musaStream_t stream)
{
    check_musa(musaMemcpyAsync(destination,
                               source.data(),
                               std::max<std::size_t>(source.size(), 1) * sizeof(T),
                               musaMemcpyHostToDevice,
                               stream),
               "musaMemcpyAsync(H2D)");
}

template <typename T>
std::vector<T> copy_from_device(const T* source, std::size_t count, musaStream_t stream)
{
    std::vector<T> result(std::max<std::size_t>(count, 1));
    check_musa(musaMemcpyAsync(result.data(), source, std::max<std::size_t>(count, 1) * sizeof(T), musaMemcpyDeviceToHost,
                               stream),
               "musaMemcpyAsync(D2H)");
    check_musa(musaStreamSynchronize(stream), "musaStreamSynchronize");
    result.resize(count);
    return result;
}

bool threshold_case(musaStream_t stream)
{
    constexpr std::int64_t rows = 3;
    constexpr std::int64_t cols = 5;
    constexpr std::int64_t stride = 8;
    const std::vector<float> input = {-.5F, 0.0F, .25F, .5F, .75F, 91.0F, 91.0F, 91.0F,
                                      1.0F, .49F, .5F, .51F, -1.0F, 91.0F, 91.0F, 91.0F,
                                      0.5F, 0.49F, 0.51F, 2.0F, 3.0F, 91.0F, 91.0F, 91.0F};
    const float threshold = .5F;
    float* device_input   = device_alloc<float>(input.size());
    bool* device_output   = device_alloc<bool>(rows * cols + 2);
    copy_to_device(device_input, input, stream);
    check_musa(musaMemsetAsync(device_output, 0, (rows * cols + 2) * sizeof(bool), stream), "musaMemsetAsync");
    check_status(morpheus::musa::threshold_f32_native(
                     device_input, device_output + 1, rows, cols, stride, threshold, static_cast<void*>(stream)),
                 "threshold_f32_native");
    const auto actual = copy_from_device(reinterpret_cast<const std::uint8_t*>(device_output), rows * cols + 2, stream);
    bool pass          = actual.front() == 0 && actual.back() == 0;
    for (std::int64_t row = 0; row < rows; ++row)
    {
        for (std::int64_t col = 0; col < cols; ++col)
        {
            const bool expected = input[static_cast<std::size_t>(row * stride + col)] >= threshold;
            pass = pass && (actual[static_cast<std::size_t>(row * cols + col + 1)] != 0) == expected;
        }
    }
    check_musa(musaFree(device_input), "musaFree(threshold input)");
    check_musa(musaFree(device_output), "musaFree(threshold output)");
    std::printf("%s matx_threshold_f32 padded_stride canary\n", pass ? "PASS" : "FAIL");
    return pass;
}

bool logits_case(musaStream_t stream)
{
    const std::vector<float> input = {-20.0F, -1.0F, 0.0F, 1.0F, 20.0F};
    float* device_input             = device_alloc<float>(input.size());
    float* device_output            = device_alloc<float>(input.size());
    copy_to_device(device_input, input, stream);
    check_status(morpheus::musa::logits_f32(device_input, device_output, input.size(), static_cast<void*>(stream)),
                 "logits_f32");
    const auto actual = copy_from_device(device_output, input.size(), stream);
    bool pass          = true;
    for (std::size_t i = 0; i < input.size(); ++i)
    {
        const float expected = 1.0F / (1.0F + std::exp(-input[i]));
        pass                 = pass && std::fabs(actual[i] - expected) <= 1.0e-6F;
    }
    check_musa(musaFree(device_input), "musaFree(logits input)");
    check_musa(musaFree(device_output), "musaFree(logits output)");
    std::printf("%s matx_logits_f32 independent_oracle\n", pass ? "PASS" : "FAIL");
    return pass;
}

bool transpose_case(musaStream_t stream)
{
    constexpr std::int64_t rows = 2;
    constexpr std::int64_t cols = 3;
    constexpr std::int64_t stride = 5;
    const std::vector<float> input = {1.0F, 2.0F, 3.0F, 77.0F, 77.0F, 4.0F, 5.0F, 6.0F, 77.0F, 77.0F};
    float* device_input                      = device_alloc<float>(input.size());
    float* device_output                     = device_alloc<float>(rows * cols);
    copy_to_device(device_input, input, stream);
    check_status(morpheus::musa::transpose_f32(
                     device_input, device_output, rows, cols, stride, static_cast<void*>(stream)),
                 "transpose_f32");
    const auto actual = copy_from_device(device_output, rows * cols, stream);
    const std::vector<float> expected = {1.0F, 4.0F, 2.0F, 5.0F, 3.0F, 6.0F};
    const bool pass                   = actual == expected;
    check_musa(musaFree(device_input), "musaFree(transpose input)");
    check_musa(musaFree(device_output), "musaFree(transpose output)");
    std::printf("%s matx_transpose_f32 strided_input\n", pass ? "PASS" : "FAIL");
    return pass;
}

bool seq_ids_case(musaStream_t stream)
{
    constexpr std::int64_t rows = 4;
    std::int32_t* device_ids    = device_alloc<std::int32_t>(rows * 3);
    check_status(morpheus::musa::create_seq_ids_i32(device_ids, rows, 7, 10, static_cast<void*>(stream)),
                 "create_seq_ids_i32");
    check_status(morpheus::musa::offset_seq_ids_i32(device_ids, rows, 3, static_cast<void*>(stream)),
                 "offset_seq_ids_i32");
    const auto actual = copy_from_device(device_ids, rows * 3, stream);
    bool pass          = true;
    for (std::int64_t row = 0; row < rows; ++row)
    {
        pass = pass && actual[static_cast<std::size_t>(row * 3)] == 13 + row && actual[static_cast<std::size_t>(row * 3 + 1)] == 0 &&
               actual[static_cast<std::size_t>(row * 3 + 2)] == 6;
    }
    check_musa(musaFree(device_ids), "musaFree(seq ids)");
    std::printf("%s matx_seq_ids_i32 create_offset\n", pass ? "PASS" : "FAIL");
    return pass;
}

bool reduce_case(musaStream_t stream)
{
    constexpr std::int64_t rows = 5;
    constexpr std::int64_t cols = 3;
    constexpr std::int64_t input_stride = 4;
    constexpr std::int64_t output_rows = 3;
    constexpr std::int64_t output_stride = 5;
    const std::vector<float> input = {1.0F, 2.0F, 3.0F, 99.0F, -1.0F, 8.0F, 0.0F, 99.0F,
                                      4.0F, 3.0F, 2.0F, 99.0F, 7.0F, -2.0F, 9.0F, 99.0F,
                                      6.0F, 1.0F, 5.0F, 99.0F};
    const std::vector<std::int32_t> ids = {10, 10, 11, 12, 12};
    float* device_input                    = device_alloc<float>(input.size());
    float* device_output                   = device_alloc<float>(output_rows * output_stride);
    std::int32_t* device_ids               = device_alloc<std::int32_t>(ids.size());
    copy_to_device(device_input, input, stream);
    copy_to_device(device_ids, ids, stream);
    check_musa(musaMemsetAsync(device_output, 0xCD, output_rows * output_stride * sizeof(float), stream),
               "musaMemsetAsync(reduce output)");
    check_status(morpheus::musa::reduce_max_f32(device_input,
                                                device_output,
                                                device_ids,
                                                rows,
                                                output_rows,
                                                cols,
                                                input_stride,
                                                output_stride,
                                                10,
                                                static_cast<void*>(stream)),
                 "reduce_max_f32");
    const auto actual = copy_from_device(device_output, output_rows * output_stride, stream);
    const std::vector<float> expected = {1.0F, 8.0F, 3.0F, 4.0F, 3.0F, 2.0F, 7.0F, 1.0F, 9.0F};
    bool pass                         = true;
    for (std::int64_t row = 0; row < output_rows; ++row)
    {
        for (std::int64_t col = 0; col < cols; ++col)
        {
            const float want = expected[static_cast<std::size_t>(row * cols + col)];
            pass = pass && actual[static_cast<std::size_t>(row * output_stride + col)] == want;
        }
        std::uint32_t guard_bits = 0;
        std::memcpy(&guard_bits, &actual[static_cast<std::size_t>(row * output_stride + cols)], sizeof(guard_bits));
        pass = pass && guard_bits == 0xCDCDCDCDU;
    }
    check_musa(musaFree(device_input), "musaFree(reduce input)");
    check_musa(musaFree(device_output), "musaFree(reduce output)");
    check_musa(musaFree(device_ids), "musaFree(reduce ids)");
    std::printf("%s matx_reduce_max_f32 grouped_rows stride\n", pass ? "PASS" : "FAIL");
    return pass;
}

bool packet_case(musaStream_t stream)
{
    constexpr std::int32_t packet_count = 3;
    const std::vector<std::uint32_t> headers = {2, 3, 1};
    const std::vector<std::uint32_t> sizes   = {3, 1, 4};
    const std::vector<std::vector<std::uint8_t>> host_packets = {
        std::vector<std::uint8_t>(32, 0), std::vector<std::uint8_t>(32, 0), std::vector<std::uint8_t>(32, 0)};
    auto packets = host_packets;
    packets[0][2] = 10;
    packets[0][3] = 11;
    packets[0][4] = 12;
    packets[1][3] = 20;
    packets[2][1] = 30;
    packets[2][2] = 31;
    packets[2][3] = 32;
    packets[2][4] = 33;
    // IPv4 source address bytes, in the same Ethernet+IPv4 layout consumed by
    // morpheus::doca::gather_src_ip.
    packets[0][26] = 192;
    packets[0][27] = 0;
    packets[0][28] = 2;
    packets[0][29] = 1;
    packets[1][26] = 198;
    packets[1][27] = 51;
    packets[1][28] = 100;
    packets[1][29] = 7;
    packets[2][26] = 203;
    packets[2][27] = 0;
    packets[2][28] = 113;
    packets[2][29] = 9;

    std::vector<std::uint8_t*> device_packets(packet_count);
    std::vector<std::uintptr_t> addresses(packet_count);
    for (std::int32_t i = 0; i < packet_count; ++i)
    {
        device_packets[static_cast<std::size_t>(i)] = device_alloc<std::uint8_t>(packets[static_cast<std::size_t>(i)].size());
        copy_to_device(device_packets[static_cast<std::size_t>(i)], packets[static_cast<std::size_t>(i)], stream);
        addresses[static_cast<std::size_t>(i)] = reinterpret_cast<std::uintptr_t>(device_packets[static_cast<std::size_t>(i)]);
    }
    auto* device_addresses = device_alloc<std::uintptr_t>(packet_count);
    auto* device_headers   = device_alloc<std::uint32_t>(packet_count);
    auto* device_sizes     = device_alloc<std::uint32_t>(packet_count);
    auto* device_offsets   = device_alloc<std::int32_t>(packet_count + 1);
    auto* device_payload   = device_alloc<std::uint8_t>(9 + 2);
    auto* device_src_ip    = device_alloc<std::uint32_t>(packet_count);
    copy_to_device(device_addresses, addresses, stream);
    copy_to_device(device_headers, headers, stream);
    copy_to_device(device_sizes, sizes, stream);
    check_status(morpheus::musa::packet_sizes_to_offsets(device_sizes, packet_count, device_offsets, static_cast<void*>(stream)),
                 "packet_sizes_to_offsets");
    check_musa(musaMemsetAsync(device_payload, 0xA5, 11, stream), "musaMemsetAsync(packet payload)");
    check_status(morpheus::musa::packet_gather_payload(device_addresses,
                                                       device_headers,
                                                       device_sizes,
                                                       device_offsets,
                                                       packet_count,
                                                       device_payload + 1,
                                                       static_cast<void*>(stream)),
                 "packet_gather_payload");
    check_status(morpheus::musa::packet_gather_src_ip(
                     device_addresses, packet_count, device_src_ip, static_cast<void*>(stream)),
                 "packet_gather_src_ip");
    const auto offsets = copy_from_device(device_offsets, packet_count + 1, stream);
    const auto payload = copy_from_device(device_payload, 11, stream);
    const auto src_ip  = copy_from_device(device_src_ip, packet_count, stream);
    const std::vector<std::uint8_t> expected_payload = {10, 11, 12, 20, 30, 31, 32, 33};
    const std::vector<std::uint32_t> expected_ip       = {0xC0000201U, 0xC6336407U, 0xCB007109U};
    bool pass                                             = offsets == std::vector<std::int32_t>({0, 3, 4, 8});
    pass = pass && payload.front() == 0xA5 && payload.back() == 0xA5;
    pass = pass && std::equal(expected_payload.begin(), expected_payload.end(), payload.begin() + 1);
    pass = pass && src_ip == expected_ip;
    for (auto* pointer : device_packets)
    {
        check_musa(musaFree(pointer), "musaFree(packet)");
    }
    check_musa(musaFree(device_addresses), "musaFree(packet addresses)");
    check_musa(musaFree(device_headers), "musaFree(packet headers)");
    check_musa(musaFree(device_sizes), "musaFree(packet sizes)");
    check_musa(musaFree(device_offsets), "musaFree(packet offsets)");
    check_musa(musaFree(device_payload), "musaFree(packet payload)");
    check_musa(musaFree(device_src_ip), "musaFree(packet src ip)");
    std::printf("%s doca_packet_payload_offsets_src_ip device_buffers\n", pass ? "PASS" : "FAIL");
    return pass;
}

bool negative_case(musaStream_t stream)
{
    const auto null_threshold = morpheus::musa::threshold_f32_native(nullptr, nullptr, 1, 1, 1, 0.0F, stream);
    const auto bad_stride = morpheus::musa::threshold_f32_native(nullptr, nullptr, 1, 2, 1, 0.0F, stream);
    const auto null_stream = morpheus::musa::logits_f32(nullptr, nullptr, 1, nullptr);
    const bool pass = null_threshold == Status::kInvalidInput && bad_stride == Status::kInvalidInput &&
                      null_stream == Status::kInvalidInput;
    std::printf("%s negative_input_guards (failed calls rejected)\n", pass ? "PASS" : "FAIL");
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
    std::printf("musa_device logical=%d name=%s cpu_fallback=0\n", logical_device, properties.name);

    musaStream_t stream = nullptr;
    check_musa(musaStreamCreate(&stream), "musaStreamCreate");
    int passed = 0;
    int failed = 0;
    const auto run = [&](bool result) {
        if (result) {
            ++passed;
        } else {
            ++failed;
        }
    };
    run(threshold_case(stream));
    run(logits_case(stream));
    run(transpose_case(stream));
    run(seq_ids_case(stream));
    run(reduce_case(stream));
    run(packet_case(stream));
    run(negative_case(stream));
    check_musa(musaStreamDestroy(stream), "musaStreamDestroy");
    std::printf("MUSA_FULL_REGRESSION_RESULT %s passed=%d failed=%d skipped=0 cpu_fallback=0\n",
                failed == 0 ? "PASS" : "FAIL",
                passed,
                failed);
    return failed == 0 ? 0 : 1;
}
