import math

import torch
import torch.nn.functional as F


class NaiveAttention(torch.nn.Module):
    """
    attention_ref in the authors' benchmarks/benchmark_flash_attention.py
    they implement a function, we implement a class because we want
    both of the naive and flash version to be interchangeable
    """

    def __init__(self, dropout_p=0.0):
        super().__init__()
        self.dropout_p = dropout_p

    def prepare(self, q, k, v, key_padding_mask=None):
        """The authors' layout: q, k and v interleaved in one tensor (B, N, 3, H, d)."""
        return torch.stack([x.transpose(1, 2) for x in (q, k, v)], dim=2), key_padding_mask

    def attend(self, qkv, key_padding_mask):
        """The attention alone, on what prepare returns. This is what bench.py times."""
        q, k, v = qkv.unbind(dim=2)
        d = qkv.size(-1)

        # score
        # Scale k and not s: (N, d) elements to divide instead of (N, N)
        s = torch.einsum("bthd,bshd->bhts", q, k / math.sqrt(d))  # (B, H, N, N)
        if key_padding_mask is not None:
            # (B, N) -> (B, 1, 1, N): broadcast over heads and queries
            s.masked_fill_(~key_padding_mask[:, None, None, :], float("-inf"))

        # softmax (row wise)
        p = torch.softmax(s, dim=-1)
        p = F.dropout(p, self.dropout_p, training=self.training)

        # attention
        return torch.einsum("bhts,bshd->bthd", p, v)  # (B, N, H, d)

    def forward(self, q, k, v, key_padding_mask=None):
        # q, k, v: (B, H, N, d); key_padding_mask: bool (B, N), True = keep
        return self.attend(*self.prepare(q, k, v, key_padding_mask)).transpose(1, 2)


class NaiveMatmulAttention(NaiveAttention):
    """
    The same computation, but faster: a stronger baseline than the authors'. Do not compare its
    speedups with the paper's.

    matmul on separate q, k and v launches about half the operations, which matters for small N.
    With a mask, backward is also faster for large N: einsum returns a view, and masking a view in
    place makes autograd copy the (N, N) gradient several more times. matmul returns no view.
    """

    def prepare(self, q, k, v, key_padding_mask=None):
        """Nothing to convert: matmul works on (B, H, N, d) directly."""
        return (q, k, v), key_padding_mask

    def attend(self, qkv, key_padding_mask):
        q, k, v = qkv
        s = torch.matmul(q, (k / math.sqrt(q.size(-1))).transpose(-2, -1))  # (B, H, N, N)
        if key_padding_mask is not None:
            s.masked_fill_(~key_padding_mask[:, None, None, :], float("-inf"))
        p = torch.softmax(s, dim=-1)
        p = F.dropout(p, self.dropout_p, training=self.training)
        return torch.matmul(p, v)  # (B, H, N, d)

    def forward(self, q, k, v, key_padding_mask=None):
        return self.attend(*self.prepare(q, k, v, key_padding_mask))
