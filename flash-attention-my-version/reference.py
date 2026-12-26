import math

import torch
import torch.nn.functional as F


class NaiveAttention(torch.nn.Module):
    """
    flash-attention-1.0.9/benchmarks/benchmark_flash_attention.py#L14
    they implement a function, we implement a class because we want 
    both of the naive and flash version to be interchangeable
    """

    def __init__(self, dropout_p=0.0):
        super().__init__()
        self.dropout_p = dropout_p

    def forward(self, q, k, v, key_padding_mask=None):
        # q, k, v: (B, H, N, d); key_padding_mask: bool (B, N), True = keep
        d = q.size(-1)
        
        # score
        # Scale k and not s, like the authors: (N, d) elements to divide instead of (N, N)
        s = q @ (k / math.sqrt(d)).transpose(-2, -1)  # (..., N, N)
        # use .transpose so it works for batch input (mutlihead)
        
        if key_padding_mask is not None :
            # (B, N) -> (B, 1, 1, N): broadcast over heads and queries
            s.masked_fill_(~key_padding_mask[:, None, None, :], float("-inf"))

        # softmax (row wise)
        p = torch.softmax(s, dim=-1)                # (..., N, N)
        p = F.dropout(p, self.dropout_p, training=self.training)
        
        # attention            
        return p @ v                                # (..., N, d)
