// Between Python and the kernels: check the tensors, allocate the output, launch.

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "attn.h"

namespace {

// The kernel only receives a raw pointer, so it cannot detect a wrong device or type itself.
void check_input(const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be on the GPU, got ", t.device());
    TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must be float32, got ", t.scalar_type());
}

at::Tensor square_forward(const at::Tensor& x_in) {
    check_input(x_in, "x");

    // The kernel reads memory in order; a transposed tensor must be copied first.
    const at::Tensor x = x_in.contiguous();
    at::Tensor out = at::empty_like(x);

    // Run on x's GPU, and on PyTorch's stream so we stay in order with its own operations.
    const c10::cuda::CUDAGuard guard(x.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    launch_square_forward(x.data_ptr<float>(), out.data_ptr<float>(), x.numel(), stream);
    return out;
}

at::Tensor square_backward(const at::Tensor& x_in, const at::Tensor& grad_out_in) {
    check_input(x_in, "x");
    check_input(grad_out_in, "grad_out");
    TORCH_CHECK(x_in.sizes() == grad_out_in.sizes(), "x and grad_out must have the same shape, got ",
                x_in.sizes(), " and ", grad_out_in.sizes());
    TORCH_CHECK(x_in.device() == grad_out_in.device(), "x and grad_out must be on the same GPU");

    const at::Tensor x = x_in.contiguous();
    const at::Tensor grad_out = grad_out_in.contiguous();
    at::Tensor grad_x = at::empty_like(x);

    const c10::cuda::CUDAGuard guard(x.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    launch_square_backward(x.data_ptr<float>(), grad_out.data_ptr<float>(),
                           grad_x.data_ptr<float>(), x.numel(), stream);
    return grad_x;
}

}  // namespace

PYBIND11_MODULE(attn_cuda, m) {
    m.def("square_forward", &square_forward, "x^2");
    m.def("square_backward", &square_backward, "2 * x * grad_out");
}
