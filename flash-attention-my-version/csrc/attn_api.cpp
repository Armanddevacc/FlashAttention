// Between Python and the kernels: check the tensors, allocate the output, launch.

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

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

half* half_ptr(const at::Tensor& t) { return reinterpret_cast<half*>(t.data_ptr<at::Half>()); }

// The mask in the order the kernels read it, or an undefined tensor if there is none.
at::Tensor prepare_mask(const std::optional<at::Tensor>& mask, const at::Tensor& q) {
    if (!mask.has_value()) return {};
    TORCH_CHECK(mask->scalar_type() == at::kBool, "key_padding_mask must be bool, got ",
                mask->scalar_type());
    TORCH_CHECK(mask->dim() == 2 && mask->size(0) == q.size(0) && mask->size(1) == q.size(2),
                "key_padding_mask must have shape (", q.size(0), ", ", q.size(2), "), got ",
                mask->sizes());
    TORCH_CHECK(mask->device() == q.device(), "key_padding_mask must be on the same GPU as q");
    return mask->contiguous();
}

const bool* mask_ptr(const at::Tensor& mask) {
    return mask.defined() ? mask.data_ptr<bool>() : nullptr;
}

AttnDropout make_dropout(double p, uint64_t seed) {
    TORCH_CHECK(p >= 0.0 && p < 1.0, "dropout_p must be in [0, 1), got ", p);
    // The kernel compares 16 random bits with an integer. Compute the scale from the rounded
    // probability, so that the average of P stays exactly the same.
    const auto threshold = static_cast<unsigned>(p * 65536.0);
    return {seed, threshold, 65536.0f / static_cast<float>(65536 - threshold)};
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
// Returns the output, then l and m, which the backward needs.
std::tuple<at::Tensor, at::Tensor, at::Tensor> attention_forward(
    const at::Tensor& q_in, const at::Tensor& k_in, const at::Tensor& v_in,
    const std::optional<at::Tensor>& mask_in, int key_tile, double dropout_p, uint64_t seed) {
    const AttnShape shape = check_inputs(q_in, k_in, v_in);
    const at::ScalarType type = q_in.scalar_type();
    TORCH_CHECK(type == at::kHalf || type == at::kFloat,
                "q, k and v must be float16 or float32, got ", type);
    // 0 is the kernel organised like the authors', which chooses its own tiles
    TORCH_CHECK(key_tile == 0 || key_tile == 64 || key_tile == 128 || key_tile == 192,
                "key_tile must be 0, 64, 128 or 192, got ", key_tile);

    const AttnDropout dropout = make_dropout(dropout_p, seed);
    TORCH_CHECK(type == at::kHalf || dropout.threshold == 0, "dropout needs float16");

    const at::Tensor mask = prepare_mask(mask_in, q_in);  // must outlive the launch call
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
    if (type == at::kHalf && key_tile == 0) {
        launch_paper_fp16(half_ptr(q), half_ptr(k), half_ptr(v), mask_ptr(mask), half_ptr(out),
                          state, shape, dropout, stream);
    } else if (type == at::kHalf) {
        launch_tiled_fp16(half_ptr(q), half_ptr(k), half_ptr(v), mask_ptr(mask),
                          half_ptr(out), state, shape, dropout, key_tile, stream);
    } else {
        launch_tiled_fp32(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
                          mask_ptr(mask), out.data_ptr<float>(), state, shape, stream);
    }
    return {out, l, m};
}

// Gradients for q, k and v. out, l and m come from attention_forward, and the mask, dropout_p and
// seed must be the ones it received.
std::tuple<at::Tensor, at::Tensor, at::Tensor> attention_backward(
    const at::Tensor& grad_in, const at::Tensor& q_in, const at::Tensor& k_in,
    const at::Tensor& v_in, const at::Tensor& out_in, const at::Tensor& l_in,
    const at::Tensor& m_in, const std::optional<at::Tensor>& mask_in, double dropout_p,
    uint64_t seed) {
    const AttnShape shape = check_inputs(q_in, k_in, v_in);
    TORCH_CHECK(q_in.scalar_type() == at::kHalf, "the backward kernel needs float16, got ",
                q_in.scalar_type());
    for (const at::Tensor* t : {&grad_in, &out_in}) {
        TORCH_CHECK(t->sizes() == q_in.sizes() && t->scalar_type() == at::kHalf &&
                        t->device() == q_in.device(),
                    "grad and out must have the shape, type and device of q");
    }
    for (const at::Tensor* t : {&l_in, &m_in}) {
        TORCH_CHECK(t->sizes() == q_in.sizes().slice(0, 3) && t->scalar_type() == at::kFloat &&
                        t->device() == q_in.device(),
                    "l and m must be the ones returned by attention_forward");
    }
    const AttnDropout dropout = make_dropout(dropout_p, seed);
    const at::Tensor mask = prepare_mask(mask_in, q_in);

    const at::Tensor q = prepare(q_in), k = prepare(k_in), v = prepare(v_in);
    const at::Tensor out = prepare(out_in), grad = prepare(grad_in);
    const at::Tensor l = l_in.contiguous(), m = m_in.contiguous();
    at::Tensor dq = at::empty_like(q), dk = at::empty_like(k), dv = at::empty_like(v);

    // Working memory: grows with N, not with N * N.
    const auto fp32 = q.options().dtype(at::kFloat);
    const at::Tensor rows = at::empty({q.size(0), q.size(1), q.size(2), 4}, fp32);
    const at::Tensor dq_partial = at::empty(q.sizes(), fp32);
    const BackwardBuffers buffers = {reinterpret_cast<float4*>(rows.data_ptr<float>()),
                                     reinterpret_cast<float4*>(dq_partial.data_ptr<float>())};

    const c10::cuda::CUDAGuard guard(q.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    launch_backward_fp16(half_ptr(q), half_ptr(k), half_ptr(v), half_ptr(out), half_ptr(grad),
                         mask_ptr(mask), l.data_ptr<float>(), m.data_ptr<float>(), buffers,
                         half_ptr(dq), half_ptr(dk), half_ptr(dv), shape, dropout, stream);
    return {dq, dk, dv};
}

// For the tests: what dropout multiplies each element of P by, for a q of this shape and seed.
at::Tensor dropout_mask(const at::Tensor& q, double dropout_p, uint64_t seed) {
    const AttnShape shape = check_inputs(q, q, q);
    at::Tensor factors = at::empty({q.size(0), q.size(1), q.size(2), q.size(2)},
                                   q.options().dtype(at::kFloat));
    const c10::cuda::CUDAGuard guard(q.device());
    launch_dropout_mask(factors.data_ptr<float>(), shape, make_dropout(dropout_p, seed),
                        c10::cuda::getCurrentCUDAStream());
    return factors;
}

}  // namespace

PYBIND11_MODULE(attn_cuda, m) {
    m.def("attention_untiled", &attention_untiled, "Untiled fp32 attention (learning step)");
    m.def("attention_forward", &attention_forward, "FlashAttention v1, float16 or float32",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("key_padding_mask") = py::none(),
          py::arg("key_tile") = 0, py::arg("dropout_p") = 0.0, py::arg("seed") = 0);
    m.def("attention_backward", &attention_backward, "Gradients for q, k and v, float16",
          py::arg("grad"), py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"), py::arg("l"),
          py::arg("m"), py::arg("key_padding_mask") = py::none(), py::arg("dropout_p") = 0.0,
          py::arg("seed") = 0);
    m.def("dropout_mask", &dropout_mask, "The dropout factors of P (for the tests)", py::arg("q"),
          py::arg("dropout_p"), py::arg("seed"));
}
