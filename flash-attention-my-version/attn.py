"""
Python side of the CUDA extension. Build it first: python setup.py build_ext --inplace
"""

import torch  # must come before attn_cuda, which needs PyTorch's libraries loaded
from torch.autograd.function import once_differentiable

import attn_cuda


class FlashAttentionFunction(torch.autograd.Function):
    """Autograd cannot see inside our kernels, so we give it the backward ourselves."""

    @staticmethod
    def forward(ctx, q, k, v, key_padding_mask, key_tile, dropout_p, seed):
        out, l, m = attn_cuda.attention_forward(
            q, k, v, key_padding_mask, key_tile, dropout_p, seed
        )
        # Everything here grows with N. P would grow with N * N: the backward recomputes it.
        ctx.save_for_backward(q, k, v, out, l, m, key_padding_mask)
        ctx.dropout_p = dropout_p
        ctx.seed = seed  # enough to drop the same elements again
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        q, k, v, out, l, m, key_padding_mask = ctx.saved_tensors
        if q.dtype != torch.float16:
            raise NotImplementedError("the backward kernel only supports float16")
        dq, dk, dv = attn_cuda.attention_backward(
            grad_out, q, k, v, out, l, m, key_padding_mask, ctx.dropout_p, ctx.seed
        )
        # one gradient per argument of forward
        return dq, dk, dv, None, None, None, None


class FlashAttention(torch.nn.Module):
    """
    FlashAttention v1 (Dao et al., 2022). Same interface as NaiveAttention. Head size 64, float16.
    float32 also works, on a slower kernel meant for testing: forward only, without dropout.

    key_tile: which float16 forward to use. It only changes the speed, not the backward.
      None: organised like the authors' code of June 2022, with their tiles on a T4: 256 keys, or
            128 with dropout or if N <= 128.
      64, 128 or 192: our first version, where each warp takes its own queries, with this many
            keys per tile. Kept to compare the two.
    """

    def __init__(self, dropout_p=0.0, key_tile=None):
        super().__init__()
        self.dropout_p = dropout_p
        self.key_tile = key_tile or 0  # 0 is how the extension spells None

    def forward(self, q, k, v, key_padding_mask=None):
        # q, k, v: (B, H, N, 64); key_padding_mask: bool (B, N), True = keep
        dropout_p = self.dropout_p if self.training else 0.0
        seed = 0
        if dropout_p > 0:
            if q.dtype == torch.float32:
                raise NotImplementedError("dropout only supports float16")
            # a new mask at each call, but reproducible with torch.manual_seed
            seed = int(torch.randint(2**63 - 1, ()))
        return FlashAttentionFunction.apply(
            q, k, v, key_padding_mask, self.key_tile, dropout_p, seed
        )
