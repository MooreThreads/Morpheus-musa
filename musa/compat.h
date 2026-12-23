/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include "backend.h"

#include <musa_runtime.h>

namespace morpheus::musa::detail {

inline Status runtime_status(musaError_t error)
{
    return error == musaSuccess ? Status::kOk : Status::kLaunchFailure;
}

}  // namespace morpheus::musa::detail
