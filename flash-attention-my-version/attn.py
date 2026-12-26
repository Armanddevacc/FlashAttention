"""
Python side of the CUDA extension. Build it first: python setup.py build_ext --inplace
"""

import torch  # must come before attn_cuda, which needs PyTorch's libraries loaded

import attn_cuda


class FlashAttentionFunction(torch.autograd.Function):
    """Autograd cannot see inside our kernels, so we give it the backward ourselves."""

    @staticmethod
    def forward(ctx, q, k, v, key_padding_mask, key_tile):
        return attn_cuda.attention_forward(q, k, v, key_padding_mask, key_tile)

    @staticmethod
    def backward(ctx, grad_out):
        raise NotImplementedError("the backward kernel is milestone A4")


class FlashAttention(torch.nn.Module):
    """
    FlashAttention v1 (Dao et al., 2022). Same interface as NaiveAttention. Head size 64, float16 (float32 also works, but on a
    slower kernel meant for testing).

    key_tile: keys per tile (B_c in the paper), 64, 128 or 192. Only affects speed.
    """

    def __init__(self, dropout_p=0.0, key_tile=128):
        super().__init__()
        self.dropout_p = dropout_p
        self.key_tile = key_tile

    def forward(self, q, k, v, key_padding_mask=None):
        # q, k, v: (B, H, N, 64); key_padding_mask: bool (B, N), True = keep
        if self.training and self.dropout_p > 0:
            raise NotImplementedError("dropout in the kernel is milestone A4")
        return FlashAttentionFunction.apply(q, k, v, key_padding_mask, self.key_tile)
