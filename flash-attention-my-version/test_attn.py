import math

import pytest
import torch
import torch.nn.functional as F
from reference import NaiveAttention, NaiveMatmulAttention


def test_naive_matches_pytorch():
    torch.manual_seed(0)

    # float64 : inefficient for GPU but so any visible gap is a bug, not rounding
    q, k, v = (torch.randn(2, 4, 128, 64, dtype=torch.float64) for _ in range(3))

    expected = F.scaled_dot_product_attention(q, k, v) # flash attention might be called here
    naive = NaiveAttention()(q, k, v)

    torch.testing.assert_close(naive, expected)


def authors_attention_ref(q, k, v, mask):
    """attention_ref from the authors' benchmark, without dropout, in our layout."""
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    s = torch.einsum("bthd,bshd->bhts", q, k / math.sqrt(q.size(-1)))
    s.masked_fill_(~mask[:, None, None, :], float("-inf"))
    out = torch.einsum("bhts,bshd->bthd", torch.softmax(s, dim=-1), v)
    return out.transpose(1, 2)


@pytest.mark.parametrize("module", [NaiveAttention, NaiveMatmulAttention])
def test_naive_matches_the_authors_reference(module):
    torch.manual_seed(0)
    qkv = [
        torch.randn(2, 4, 100, 64, dtype=torch.float64, requires_grad=True)
        for _ in range(3)
    ]
    mask = torch.arange(100) < torch.tensor([[100], [83]])
    dout = torch.randn(2, 4, 100, 64, dtype=torch.float64)

    expected = authors_attention_ref(*qkv, mask)
    out = module()(*qkv, mask)
    torch.testing.assert_close(out, expected)

    expected_grads = torch.autograd.grad(expected, qkv, dout)
    grads = torch.autograd.grad(out, qkv, dout)
    torch.testing.assert_close(grads, expected_grads)
