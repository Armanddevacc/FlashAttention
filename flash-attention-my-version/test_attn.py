import torch
import torch.nn.functional as F
from reference import NaiveAttention


def test_naive_matches_pytorch():
    torch.manual_seed(0)

    # float64 : inefficient for GPU but so any visible gap is a bug, not rounding
    q, k, v = (torch.randn(2, 4, 128, 64, dtype=torch.float64) for _ in range(3))

    expected = F.scaled_dot_product_attention(q, k, v) # flash attention might be called here
    naive = NaiveAttention()(q, k, v)

    torch.testing.assert_close(naive, expected)