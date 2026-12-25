import pytest
import torch

# Skip only when there is no GPU: on a GPU machine, a missing build must fail, not skip.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the extension needs a GPU"
)


# around the block size of 256 threads, plus an empty tensor
@pytest.mark.parametrize("n", [0, 1, 255, 256, 257, 100_000])
def test_square_matches_pytorch(n):
    from attn import Square

    torch.manual_seed(0)
    x = torch.randn(n, device="cuda", requires_grad=True)
    grad_out = torch.randn_like(x)

    out = Square()(x)
    (grad_x,) = torch.autograd.grad(out, x, grad_out)

    torch.testing.assert_close(out, x**2)
    torch.testing.assert_close(grad_x, 2 * x * grad_out)


def test_non_contiguous_input():
    from attn import Square

    x = torch.randn(300, 7, device="cuda").t().requires_grad_()
    grad_out = torch.randn(300, 7, device="cuda").t()

    out = Square()(x)
    (grad_x,) = torch.autograd.grad(out, x, grad_out)

    torch.testing.assert_close(out, x**2)
    torch.testing.assert_close(grad_x, 2 * x * grad_out)


def test_rejects_wrong_inputs():
    from attn import Square

    with pytest.raises(RuntimeError, match="must be on the GPU"):
        Square()(torch.randn(4))
    with pytest.raises(RuntimeError, match="must be float32"):
        Square()(torch.randn(4, device="cuda", dtype=torch.float16))
