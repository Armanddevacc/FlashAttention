import pytest
import torch

from reference import NaiveAttention

# Skip only when there is no GPU: on a GPU machine, a missing build must fail, not skip.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the extension needs a GPU"
)

# around the tile sizes (16, 64, 128, 256)
SEQ_LENS = [1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 193, 256, 257, 300, 1024]
MASKS = ["none", "padding", "random"]


def make_inputs(N, dtype, B=2, H=3):
    torch.manual_seed(0)
    return tuple(torch.randn(B, H, N, 64, device="cuda", dtype=dtype) for _ in range(3))


def make_mask(kind, N, B=2):
    if kind == "none":
        return None
    if kind == "padding":  # a different length for each sequence
        lengths = torch.tensor([[max(1, N - 20)], [max(1, N // 3)]], device="cuda")
        return torch.arange(N, device="cuda") < lengths
    mask = torch.rand(B, N, device="cuda") < 0.5
    mask[:, -1:] = True  # with no key at all, softmax is undefined
    return mask


def keep_real(out, mask):
    """FlashAttention gives 0 for the padding, so set the same in naive's output."""
    return out if mask is None else out * mask[:, None, :, None]


def check_fp16(out, q, k, v, mask=None):
    """The official repo's criterion: at most twice the error of naive fp16."""
    assert out.dtype == torch.float16 and out.shape == q.shape
    ref = keep_real(NaiveAttention()(q.float(), k.float(), v.float(), mask), mask)
    naive = keep_real(NaiveAttention()(q, k, v, mask), mask)
    naive_error = (naive.float() - ref).abs()
    error = (out.float() - ref).abs()
    assert error.max() <= 2 * naive_error.max()
    assert error.mean() <= 2 * naive_error.mean()


@pytest.mark.parametrize("mask_kind", MASKS)
@pytest.mark.parametrize("N", SEQ_LENS)
def test_fp16_error_at_most_twice_naive(N, mask_kind):
    from attn import FlashAttention

    q, k, v = make_inputs(N, torch.float16)
    mask = make_mask(mask_kind, N)
    out = FlashAttention()(q, k, v, mask)
    check_fp16(out, q, k, v, mask)


def test_max_grows_along_the_row():
    """Scores that increase with the key force a rescale of O at every tile."""
    from attn import FlashAttention

    q, k, v = make_inputs(512, torch.float16)
    q = q.abs()
    k = k.abs() * torch.linspace(0, 1, 512, device="cuda", dtype=k.dtype)[:, None]
    check_fp16(FlashAttention()(q, k, v), q, k, v)


def test_first_key_tiles_entirely_masked():
    from attn import FlashAttention

    q, k, v = make_inputs(400, torch.float16)
    mask = (torch.arange(400, device="cuda") >= 300).expand(2, 400)
    check_fp16(FlashAttention()(q, k, v, mask), q, k, v, mask)


def test_masked_keys_have_no_influence():
    from attn import FlashAttention

    q, k, v = make_inputs(200, torch.float16)
    mask = make_mask("random", 200)
    expected = FlashAttention()(q, k, v, mask)

    hidden = ~mask[:, None, :, None]
    out = FlashAttention()(
        q, k.masked_fill(hidden, 50.0), v.masked_fill(hidden, 1000.0), mask
    )
    assert torch.equal(out, expected)


def test_non_contiguous_and_misaligned_inputs():
    from attn import FlashAttention

    q, k, v = make_inputs(100, torch.float16)
    expected = FlashAttention()(q, k, v)

    # the usual layout in a ViT: (B, N, H, d) then transpose
    q_t = q.transpose(1, 2).contiguous().transpose(1, 2)
    # starts 2 bytes after an aligned address
    k_shifted = torch.cat([k.new_zeros(1), k.flatten()])[1:].view(k.shape)

    assert torch.equal(FlashAttention()(q_t, k_shifted, v), expected)


# --- Backward and dropout (A4) ---


def run_with_gradients(fn, q, k, v, grad, dtype):
    """Output of fn, then the gradients for q, k and v, all in fp32."""
    q, k, v = (x.detach().to(dtype).requires_grad_() for x in (q, k, v))
    out = fn(q, k, v)
    grads = torch.autograd.grad(out, (q, k, v), grad.to(dtype))
    return [x.detach().float() for x in (out, *grads)]


def check_gradients(q, k, v, mask=None):
    """
    Same criterion as check_fp16, for the output and the gradients of k and v. Not dq: the
    authors' backward has a race condition on it, see attn.py.
    """
    from attn import FlashAttention

    grad = torch.randn_like(q)
    if mask is not None:  # FlashAttention has no output for the padding
        grad = grad * mask[:, None, :, None]

    def naive(q, k, v):
        return keep_real(NaiveAttention()(q, k, v, mask), mask)

    def flash(q, k, v):
        return FlashAttention()(q, k, v, mask)

    results = run_with_gradients(flash, q, k, v, grad, torch.float16)
    naive_results = run_with_gradients(naive, q, k, v, grad, torch.float16)
    refs = run_with_gradients(naive, q, k, v, grad, torch.float32)

    # With one key, dk is exactly 0. Naive finds 0, but the kernel uses O as rounded to fp16, so
    # it finds that rounding error instead. From about 8 keys on, naive is worse.
    # The bound: O is off by at most 2^-11 of its value, which reaches dk through
    # D = sum(grad * O), then a product with q, and the division by sqrt(64).
    atol = dict.fromkeys(("out", "dq", "dk", "dv"), 1e-6)
    fewest_keys = q.size(2) if mask is None else mask.sum(dim=-1).min()
    if fewest_keys < 8:
        d_error = 2**-11 * (grad.float() * refs[0]).abs().sum(dim=-1, keepdim=True)
        atol["dk"] += (d_error * q.float().abs()).sum(dim=-2).max() / 8

    for name, x, x_naive, ref in zip(
        ("out", "dq", "dk", "dv"), results, naive_results, refs
    ):
        if name == "dq":
            continue
        error, naive_error = (x - ref).abs(), (x_naive - ref).abs()
        assert error.max() <= 2 * naive_error.max() + atol[name], name
        assert error.mean() <= 2 * naive_error.mean() + atol[name], name


@pytest.mark.parametrize("mask_kind", MASKS)
@pytest.mark.parametrize("N", SEQ_LENS)
def test_gradient_error_at_most_twice_naive(N, mask_kind):
    q, k, v = make_inputs(N, torch.float16)
    check_gradients(q, k, v, make_mask(mask_kind, N))


def test_non_contiguous_incoming_gradient():
    """With one sequence, or a gradient of ones from sum(), nothing forces a copy."""
    q, k, v = (x[:1] for x in make_inputs(100, torch.float16))
    check_gradients(q, k, v)

    from attn import FlashAttention

    q, k, v = (x.requires_grad_() for x in (q, k, v))
    grads = []
    for grad in (torch.ones_like(q), q.new_ones(1).expand_as(q)):
        out = FlashAttention()(q, k, v)
        grads.append(torch.autograd.grad(out, (k, v), grad))
    for contiguous, expanded in zip(*grads):
        torch.testing.assert_close(contiguous, expanded)


def test_masked_keys_get_no_gradient():
    from attn import FlashAttention

    q, k, v = (x.requires_grad_() for x in make_inputs(200, torch.float16))
    mask = make_mask("random", 200)
    out = FlashAttention()(q, k, v, mask)
    _, dk, dv = torch.autograd.grad(out, (q, k, v), torch.randn_like(out))
    hidden = (~mask[:, None, :, None]).expand_as(dk)
    assert (dk[hidden] == 0).all() and (dv[hidden] == 0).all()
    assert (dk[~hidden] != 0).any() and (dv[~hidden] != 0).any()


def test_dropout_follows_manual_seed_and_training_mode():
    from attn import FlashAttention

    q, k, v = make_inputs(100, torch.float16)
    flash = FlashAttention(dropout_p=0.1).train()
    torch.manual_seed(0)
    first, second = flash(q, k, v), flash(q, k, v)
    torch.manual_seed(0)
    assert torch.equal(flash(q, k, v), first)
    assert not torch.equal(first, second)
    assert torch.equal(flash.eval()(q, k, v), FlashAttention()(q, k, v))


def test_memory_grows_linearly():
    from bench import peak_memory

    small, large = (peak_memory("flash", N, batch=2) for N in (2048, 4096))
    assert large < 2.2 * small  # it would be 4 times more with P in memory


def test_fp32_fails_loudly():
    from attn import FlashAttention

    with pytest.raises(NotImplementedError):
        FlashAttention()(*make_inputs(16, torch.float32))
