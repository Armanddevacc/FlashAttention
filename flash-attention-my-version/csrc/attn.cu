// Placeholder kernels (milestone A2): an elementwise square, only here to prove that the
// build works. The attention kernels of A3 and A4 replace them.

#include "attn.h"

#include <stdexcept>
#include <string>

namespace {

constexpr int kThreadsPerBlock = 256;

// Every thread runs this function once and handles a single element.
__global__ void square_forward_kernel(const float* x, float* out, int64_t n) {
    // blockIdx is 32-bit: cast before multiplying so large tensors don't overflow
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {  // the last block usually has more threads than elements left
        out[i] = x[i] * x[i];
    }
}

__global__ void square_backward_kernel(const float* x, const float* grad_out, float* grad_x,
                                       int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        grad_x[i] = 2.0f * x[i] * grad_out[i];
    }
}

unsigned int num_blocks(int64_t n) {
    return static_cast<unsigned int>((n + kThreadsPerBlock - 1) / kThreadsPerBlock);  // round up
}

// Catches a launch that was refused (bad grid size...). Errors inside a running kernel,
// such as an invalid address, only show up at the next synchronisation.
void check_launch(const char* name) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace

void launch_square_forward(const float* x, float* out, int64_t n, cudaStream_t stream) {
    if (n == 0) return;  // CUDA refuses an empty grid
    // <<<number of blocks, threads per block, bytes of dynamic shared memory, stream>>>
    square_forward_kernel<<<num_blocks(n), kThreadsPerBlock, 0, stream>>>(x, out, n);
    check_launch("square_forward");
}

void launch_square_backward(const float* x, const float* grad_out, float* grad_x, int64_t n,
                            cudaStream_t stream) {
    if (n == 0) return;
    square_backward_kernel<<<num_blocks(n), kThreadsPerBlock, 0, stream>>>(x, grad_out, grad_x, n);
    check_launch("square_backward");
}
