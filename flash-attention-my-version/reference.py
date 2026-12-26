import math

import torch
import torch.nn.functional as F


class NaiveAttention(torch.nn.Module):
    """
    The same steps as attention_ref in the authors' benchmarks/benchmark_flash_attention.py
    they implement a function, we implement a class because we want
    both of the naive and flash version to be interchangeable

    They use einsum on q, k and v packed in one tensor. We use matmul on separate tensors: the
    result is the same with about half the PyTorch operations. For small N, launching these
    operations takes longer than computing, so einsum made naive look slower than it has to be.
    """

    def __init__(self, dropout_p=0.0):
        super().__init__()
        self.dropout_p = dropout_p

    def prepare(self, q, k, v, key_padding_mask=None):
        """Nothing to convert: matmul works on (B, H, N, d) directly."""
        return (q, k, v), key_padding_mask

    def attend(self, qkv, key_padding_mask):
        """The attention alone, on what prepare returns. This is what bench.py times."""
        q, k, v = qkv
        d = q.size(-1)

        # score
        # Scale k and not s: (N, d) elements to divide instead of (N, N)
        s = torch.matmul(q, (k / math.sqrt(d)).transpose(-2, -1))  # (B, H, N, N)
        if key_padding_mask is not None:
            # (B, N) -> (B, 1, 1, N): broadcast over heads and queries
            s.masked_fill_(~key_padding_mask[:, None, None, :], float("-inf"))

        # softmax (row wise)
        p = torch.softmax(s, dim=-1)
        p = F.dropout(p, self.dropout_p, training=self.training)

        # attention
        return torch.matmul(p, v)  # (B, H, N, d)

    def forward(self, q, k, v, key_padding_mask=None):
        # q, k, v: (B, H, N, d); key_padding_mask: bool (B, N), True = keep
        return self.attend(*self.prepare(q, k, v, key_padding_mask))
