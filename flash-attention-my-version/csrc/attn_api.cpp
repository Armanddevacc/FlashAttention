// Between Python and the kernels: check the tensors, allocate the output, launch.

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>
#include <optional>

#include "attn.h"

namespace {

// The kernels only receive raw pointers, so they cannot detect a wrong device, type or shape.
AttnShape check_inputs(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v) {
    TORCH_CHECK(q.dim() == 4 && q.size(3) == kHeadDim, "q must have shape (B, H, N, ", kHeadDim,
                "), got ", q.sizes());
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                "q, k and v must have the same shape, got ", q.sizes(), ", ", k.sizes(), " and ",
                v.sizes());
    for (const at::Tensor* t : {&q, &k, &v}) {
        TORCH_CHECK(t->is_cuda(), "q, k and v must be on the GPU, got ", t->device());
        TORCH_CHECK(t->device() == q.device(), "q, k and v must be on the same GPU");
        TORCH_CHECK(t->scalar_type() == q.scalar_type(), "q, k and v must have the same type");
    }
    constexpr int64_t kMax = std::numeric_limits<int>::max() / kHeadDim;
    TORCH_CHECK(q.size(0) <= kMax && q.size(1) <= kMax && q.size(2) <= kMax, "input too large");
    return {static_cast<int>(q.size(0)), static_cast<int>(q.size(1)), static_cast<int>(q.size(2))};
}

// The kernels read memory in order, 16 bytes at a time: a transposed or misaligned tensor must
// be copied first.
at::Tensor prepare(const at::Tensor& t) {
    const at::Tensor c = t.contiguous();
    return reinterpret_cast<uintptr_t>(c.data_ptr()) % 16 == 0 ? c : c.clone();
}

const half* half_ptr(const at::Tensor& t) {
    return reinterpret_cast<const half*>(t.data_ptr<at::Half>());
}

// Step 1 of A3, kept for learning and testing: fp32 only, no mask.
at::Tensor attention_untiled(const at::Tensor& q_in, const at::Tensor& k_in,
                             const at::Tensor& v_in) {
    const AttnShape shape = check_inputs(q_in, k_in, v_in);
    TORCH_CHECK(q_in.scalar_type() == at::kFloat, "q, k and v must be float32, got ",
                q_in.scalar_type());
    TORCH_CHECK(shape.n <= kMaxUntiledLen, "the untiled kernel supports N <= ", kMaxUntiledLen);

    const at::Tensor q = prepare(q_in), k = prepare(k_in), v = prepare(v_in);
    at::Tensor out = at::empty_like(q);

    // Run on q's GPU, and on PyTorch's stream so we stay in order with its own operations.
    const c10::cuda::CUDAGuard guard(q.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    launch_untiled_fp32(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
                        out.data_ptr<float>(), shape, stream);
    return out;
}

// The tiled kernels: tensor cores for float16, plain multiplications for float32.
at::Tensor attention_forward(const at::Tensor& q_in, const at::Tensor& k_in,
                             const at::Tensor& v_in, const std::optional<at::Tensor>& mask_in,
                             int key_tile) {
    const AttnShape shape = check_inputs(q_in, k_in, v_in);
    const at::ScalarType type = q_in.scalar_type();
    TORCH_CHECK(type == at::kHalf || type == at::kFloat,
                "q, k and v must be float16 or float32, got ", type);
    TORCH_CHECK(key_tile == 64 || key_tile == 128 || key_tile == 192,
                "key_tile must be 64, 128 or 192, got ",
                key_tile);

    at::Tensor mask;  // must outlive the launch call
    if (mask_in.has_value()) {
        TORCH_CHECK(mask_in->scalar_type() == at::kBool, "key_padding_mask must be bool, got ",
                    mask_in->scalar_type());
        TORCH_CHECK(mask_in->dim() == 2 && mask_in->size(0) == shape.batch &&
                        mask_in->size(1) == shape.n,
                    "key_padding_mask must have shape (", shape.batch, ", ", shape.n, "), got ",
                    mask_in->sizes());
        TORCH_CHECK(mask_in->device() == q_in.device(),
                    "key_padding_mask must be on the same GPU as q");
        mask = mask_in->contiguous();
    }
    const bool* mask_ptr = mask.defined() ? mask.data_ptr<bool>() : nullptr;

    const at::Tensor q = prepare(q_in), k = prepare(k_in), v = prepare(v_in);
    at::Tensor out = at::empty_like(q);

    // PyTorch only reuses this memory for work queued after ours, so it can be freed on return.
    const auto fp32 = q.options().dtype(at::kFloat);
    const at::Tensor o = at::empty(q.sizes(), fp32);
    const at::Tensor l = at::empty(q.sizes().slice(0, 3), fp32);
    const at::Tensor m = at::empty_like(l);
    const AttnState state = {o.data_ptr<float>(), l.data_ptr<float>(), m.data_ptr<float>()};

    const c10::cuda::CUDAGuard guard(q.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    if (type == at::kHalf) {
        launch_tiled_fp16(half_ptr(q), half_ptr(k), half_ptr(v), mask_ptr,
                          reinterpret_cast<half*>(out.data_ptr<at::Half>()), state, shape,
                          key_tile, stream);
    } else {
        launch_tiled_fp32(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), mask_ptr,
                          out.data_ptr<float>(), state, shape, stream);
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(attn_cuda, m) {
    m.def("attention_untiled", &attention_untiled, "Untiled fp32 attention (learning step)");
    m.def("attention_forward", &attention_forward, "FlashAttention v1, float16 or float32",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("key_padding_mask") = py::none(),
          py::arg("key_tile") = 128);
}
