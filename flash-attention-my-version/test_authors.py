import authors
import pytest
import torch
from reference import NaiveAttention

needs_their_kernel = pytest.mark.skipif(
    not torch.cuda.is_available() or not list(authors.CHECKOUT.glob("*.so")),
    reason="needs a GPU and the authors' code, see authors.py",
)


def make_case(N, use_mask, dtype=torch.float32, device="cpu"):
    torch.manual_seed(0)
    q, k, v, grad = (
        torch.randn(3, 2, N, 64, dtype=dtype, device=device) for _ in range(4)
    )
    qkv = [x.requires_grad_() for x in (q, k, v)]
    lengths = torch.tensor([[N], [N - 5], [N - 20]], device=device)
    mask = torch.arange(N, device=device) < lengths if use_mask else None
    return qkv, grad, mask


@pytest.mark.parametrize("use_mask", [False, True])
def test_their_naive_matches_ours(use_mask):
    qkv, grad, mask = make_case(40, use_mask)
    ours = NaiveAttention()(*qkv, key_padding_mask=mask)
    grads = torch.stack(torch.autograd.grad(ours, qkv, grad))  # (3, B, H, N, d)

    (x,), their_grad, their_mask = authors.naive_inputs(qkv, grad, mask)
    theirs = authors.AuthorsNaive()(x, key_padding_mask=their_mask)
    (dx,) = torch.autograd.grad(theirs, x, their_grad)
    torch.testing.assert_close(theirs.transpose(1, 2), ours)
    torch.testing.assert_close(dx.permute(2, 0, 3, 1, 4), grads)


def test_flash_inputs_remove_the_padding():
    qkv, grad, mask = make_case(40, True)
    (packed,), packed_grad, (cu_seqlens, longest) = authors.flash_inputs(
        qkv, grad, mask
    )
    assert packed.shape == (95, 3, 2, 64) and packed.is_contiguous()
    assert packed_grad.shape == (95, 2, 64)
    assert cu_seqlens.tolist() == [0, 40, 75, 95] and cu_seqlens.dtype == torch.int32
    assert longest == 40
    # first token of the second sequence, keys, second head
    torch.testing.assert_close(packed[40, 1, 1], qkv[1][1, 1, 0])


@needs_their_kernel
@pytest.mark.parametrize("use_mask", [False, True])
@pytest.mark.parametrize("N", [128, 300, 512])
def test_their_kernel_matches_naive(N, use_mask):
    qkv, grad, mask = make_case(N, use_mask, torch.float16, "cuda")
    expected = NaiveAttention()(*[x.float() for x in qkv], key_padding_mask=mask)
    expected = expected.transpose(1, 2)
    expected = expected.flatten(0, 1) if mask is None else expected[mask]
    (packed,), _, their_mask = authors.flash_inputs(qkv, grad, mask)
    out = authors.AuthorsFlash()(packed, key_padding_mask=their_mask)
    torch.testing.assert_close(out.float(), expected, atol=5e-3, rtol=0)
