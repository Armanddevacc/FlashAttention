"""
Python side of the CUDA extension. Build it first: python setup.py build_ext --inplace

The kernel is the authors', from 4 June 2022 (commit bd60750e). csrc/ and flash_attn_interface.py
are their files (Apache 2.0), with one change: their fix of 25 June (ea38d3d2) for a race condition
on dQ in the backward. The results recorded up to 27 December 2026 were measured without it.
"""

import torch  # must come before flash_attn_cuda, which needs PyTorch's libraries loaded
from flash_attn_interface import flash_attn_func


class FlashAttention(torch.nn.Module):
    """
    FlashAttention v1 (Dao et al., 2022). Same interface as NaiveAttention. float16 only.
    The kernel has no mask: the padding is removed before it, and its output is 0 there.
    """

    def __init__(self, dropout_p=0.0):
        super().__init__()
        self.dropout_p = dropout_p

    def prepare(self, q, k, v, key_padding_mask=None):
        """What the kernel takes: the real tokens (total, 3, H, d), and where sequences start."""
        qkv = torch.stack([x.transpose(1, 2) for x in (q, k, v)], dim=2)
        B, N = qkv.shape[:2]
        if key_padding_mask is None:
            lengths = torch.full((B,), N, device=q.device)
            qkv = qkv.flatten(0, 1)
        else:
            lengths = key_padding_mask.sum(dim=1)
            qkv = qkv[key_padding_mask]
        starts = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
        longest = int(lengths.max())
        if longest > 256:
            # On a T4 without dropout, their forward pads this to a multiple of 256, but their
            # backward to a multiple of 128. It is also the stride of softmax_lse, so if the two
            # differ, the backward reads the wrong values. A multiple of 256 suits both.
            longest = (longest + 255) // 256 * 256
        return qkv, (starts, longest)

    def attend(self, qkv, sequences):
        """The kernel alone, on what prepare returns. This is what bench.py times."""
        starts, longest = sequences
        dropout_p = self.dropout_p if self.training else 0.0
        return flash_attn_func(qkv, starts, dropout_p, longest)

    def forward(self, q, k, v, key_padding_mask=None):
        # q, k, v: (B, H, N, d); key_padding_mask: bool (B, N), True = keep
        if q.dtype != torch.float16:
            raise NotImplementedError("the kernel only supports float16")
        B, H, N, d = q.shape
        packed = self.attend(*self.prepare(q, k, v, key_padding_mask))
        if packed.requires_grad:
            # their backward reads the gradient as contiguous, without checking that it is
            packed.register_hook(lambda grad: grad.contiguous())
        if key_padding_mask is None:
            out = packed.view(B, N, H, d)
        else:
            out = packed.new_zeros(B, N, H, d)
            out[key_padding_mask] = packed
        return out.transpose(1, 2)
