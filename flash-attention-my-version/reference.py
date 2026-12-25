import torch
import math


class NaiveAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q, k, v):
        # q, k, v: (..., N, d)
        d = q.size(-1)
        
        # score
        s = q @ k.transpose(-2, -1) / math.sqrt(d)  # (..., N, N)
        # use .transpose so it works for batch input (mutlihead)
        
        # softmax (row wise)
        p = torch.softmax(s, dim=-1)                # (..., N, N)
        
        # attention
        o = p @ v                                   # (..., N, d)
        return o
