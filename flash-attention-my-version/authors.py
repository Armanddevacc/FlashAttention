"""
The authors' own benchmark, to run next to ours: their naive attention and their kernel, at the
commit Figure 8 was almost certainly measured with. Nothing of theirs is modified. To build it,
from the root of the repo:

    git clone https://github.com/Dao-AILab/flash-attention.git flash-attention-bd60750
    cd flash-attention-bd60750 && git checkout bd60750e && python setup.py build_ext --inplace

Two things differ from our interface:
  - q, k and v are interleaved in one tensor (batch, N, 3, heads, d), for their naive version too.
  - Their kernel has no mask: the padding is removed beforehand, and cu_seqlens says where each
    sequence starts. Like in their benchmark, removing it is not part of the timing.

Their backward has a race condition on dQ (fixed later in ea38d3d2): time it, do not trust dQ.
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

CHECKOUT = Path(__file__).resolve().parent.parent / "flash-attention-bd60750"


def interleave(q, k, v):
    """Three (batch, heads, N, d) -> one (batch, N, 3, heads, d)."""
    return torch.stack([x.detach().transpose(1, 2) for x in (q, k, v)], dim=2)


def naive_inputs(qkv, grad, mask):
    """Our inputs -> theirs, for AuthorsNaive: (inputs, grad, mask)."""
    return (
        [interleave(*qkv).requires_grad_()],
        grad.transpose(1, 2).contiguous(),
        mask,
    )


def flash_inputs(qkv, grad, mask):
    """Our inputs -> theirs, for AuthorsFlash. The mask becomes (cu_seqlens, longest length)."""
    batch, _, N, _ = grad.shape
    if mask is None:
        mask = torch.ones(batch, N, dtype=torch.bool, device=grad.device)
    lengths = mask.sum(dim=1)
    cu_seqlens = F.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
    # indexing with the mask keeps the real tokens only: (total, 3, heads, d)
    packed = interleave(*qkv)[mask].requires_grad_()
    return [packed], grad.transpose(1, 2)[mask], (cu_seqlens, int(lengths.max()))


class AuthorsNaive(torch.nn.Module):
    """attention_ref in their benchmarks/benchmark_flash_attention.py. The mask is optional here."""

    def __init__(self, dropout_p=0.0):
        super().__init__()
        self.dropout_p = dropout_p

    def forward(self, qkv, key_padding_mask=None):
        q, k, v = qkv.unbind(dim=2)
        d = qkv.shape[-1]
        scores = torch.einsum("bthd,bshd->bhts", q, k / math.sqrt(d))
        if key_padding_mask is not None:
            scores.masked_fill_(~key_padding_mask[:, None, None, :], float("-inf"))
        attention = torch.softmax(scores, dim=-1)
        attention = F.dropout(attention, self.dropout_p, training=self.training)
        return torch.einsum("bhts,bshd->bthd", attention, v)


class AuthorsFlash(torch.nn.Module):
    """Their kernel, called through their own autograd function."""

    def __init__(self, dropout_p=0.0):
        super().__init__()
        if str(CHECKOUT) not in sys.path:
            sys.path.insert(0, str(CHECKOUT))
        from flash_attn.flash_attn_interface import flash_attn_func

        self.flash_attn_func = flash_attn_func
        self.dropout_p = dropout_p

    def forward(self, qkv, key_padding_mask):
        cu_seqlens, max_length = key_padding_mask  # from flash_inputs
        dropout_p = self.dropout_p if self.training else 0.0
        return self.flash_attn_func(qkv, cu_seqlens, dropout_p, max_length)
