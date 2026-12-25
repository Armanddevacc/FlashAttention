"""
Python side of the CUDA extension. Build it first: python setup.py build_ext --inplace

Square is a placeholder (milestone A2). The attention module of A3 will have the same
structure, with the interface of NaiveAttention.
"""

import torch  # must come before attn_cuda, which needs PyTorch's libraries loaded

import attn_cuda


class SquareFunction(torch.autograd.Function):
    """Autograd cannot see inside our kernels, so we give it the backward ourselves."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return attn_cuda.square_forward(x)

    @staticmethod
    @torch.autograd.function.once_differentiable  # no second derivatives
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return attn_cuda.square_backward(x, grad_out)


class Square(torch.nn.Module):
    def forward(self, x):
        return SquareFunction.apply(x)
