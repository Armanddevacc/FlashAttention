#pragma once

#include <cstdint>

#include <cuda_runtime.h>

// Defined in attn.cu, called from attn_api.cpp. Pointers are GPU addresses.
// These calls return before the GPU has finished: the work is queued on `stream`.

// out[i] = x[i]^2
void launch_square_forward(const float* x, float* out, int64_t n, cudaStream_t stream);

// grad_x[i] = 2 * x[i] * grad_out[i]
void launch_square_backward(const float* x, const float* grad_out, float* grad_x, int64_t n,
                            cudaStream_t stream);
