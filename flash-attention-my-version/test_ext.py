import pytest
import torch

from reference import NaiveAttention

# Skip only when there is no GPU: on a GPU machine, a missing build must fail, not skip.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the extension needs a GPU"
)

# around the tile sizes (16, 32, 64, 128, 192, 256), plus an empty sequence
SEQ_LENS = [0, 1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 193, 257, 300, 1024]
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


def check_fp32(out, q, k, v, mask=None):
    expected = NaiveAttention()(q.double(), k.double(), v.double(), mask)
    torch.testing.assert_close(out.double(), expected, rtol=1e-4, atol=1e-5)


def check_fp16(out, q, k, v, mask=None):
    """The official repo's criterion: at most twice the error of naive fp16."""
    assert out.dtype == torch.float16 and out.shape == q.shape
    if out.numel() == 0:
        return
    ref = NaiveAttention()(q.float(), k.float(), v.float(), mask)
    naive_error = (NaiveAttention()(q, k, v, mask).float() - ref).abs()
    error = (out.float() - ref).abs()
    assert error.max() <= 2 * naive_error.max()
    assert error.mean() <= 2 * naive_error.mean()


@pytest.mark.parametrize("N", SEQ_LENS)
def test_untiled_fp32(N):
    import attn  # noqa: F401  (loads PyTorch's libraries before attn_cuda)
    import attn_cuda

    q, k, v = make_inputs(N, torch.float32)
    check_fp32(attn_cuda.attention_untiled(q, k, v), q, k, v)


@pytest.mark.parametrize("mask_kind", MASKS)
@pytest.mark.parametrize("N", SEQ_LENS)
def test_tiled_fp32(N, mask_kind):
    from attn import FlashAttention

    q, k, v = make_inputs(N, torch.float32)
    mask = make_mask(mask_kind, N)
    check_fp32(FlashAttention()(q, k, v, mask), q, k, v, mask)


@pytest.mark.parametrize("key_tile", [64, 128, 192])
@pytest.mark.parametrize("mask_kind", MASKS)
@pytest.mark.parametrize("N", SEQ_LENS)
def test_fp16_error_at_most_twice_naive(N, mask_kind, key_tile):
    from attn import FlashAttention

    q, k, v = make_inputs(N, torch.float16)
    mask = make_mask(mask_kind, N)
    out = FlashAttention(key_tile=key_tile)(q, k, v, mask)
    check_fp16(out, q, k, v, mask)


def test_max_grows_along_the_row():
    """Scores that increase with the key force a rescale of O at every tile."""
    from attn import FlashAttention

    q, k, v = make_inputs(512, torch.float16)
    q = q.abs()
    k = k.abs() * torch.linspace(0, 1, 512, device="cuda", dtype=k.dtype)[:, None]
    check_fp16(FlashAttention()(q, k, v), q, k, v)


def test_first_key_tiles_entirely_masked():
    """l is still 0 after the first tiles, which must not produce NaN."""
    from attn import FlashAttention

    q, k, v = make_inputs(400, torch.float16)
    mask = (torch.arange(400, device="cuda") >= 300).expand(2, 400)
    check_fp16(FlashAttention()(q, k, v, mask), q, k, v, mask)
    q, k, v = q.float(), k.float(), v.float()
    check_fp32(FlashAttention()(q, k, v, mask), q, k, v, mask)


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


def test_rejects_wrong_inputs():
    from attn import FlashAttention

    flash = FlashAttention()
    q, k, v = make_inputs(16, torch.float16)

    with pytest.raises(RuntimeError, match="must be on the GPU"):
        flash(q.cpu(), k.cpu(), v.cpu())
    with pytest.raises(RuntimeError, match="must be float16 or float32"):
        flash(q.double(), k.double(), v.double())
    with pytest.raises(RuntimeError, match="must have the same type"):
        flash(q, k.float(), v)
    with pytest.raises(RuntimeError, match="must have shape"):
        flash(q[..., :32], k[..., :32], v[..., :32])
    with pytest.raises(RuntimeError, match="must have the same shape"):
        flash(q, k[:, :, :8], v[:, :, :8])
    with pytest.raises(RuntimeError, match="key_padding_mask must have shape"):
        flash(q, k, v, torch.ones(2, 8, device="cuda", dtype=torch.bool))


# --- Backward and dropout (A4) ---


def naive_with_dropout(q, k, v, mask, factors):
    """Naive attention, with the dropout chosen by us: factors multiplies P, elementwise."""
    s = q @ k.transpose(-2, -1) / 8  # sqrt(64)
    if mask is not None:
        s = s.masked_fill(~mask[:, None, None, :], float("-inf"))
    return (torch.softmax(s, dim=-1) * factors.to(q.dtype)) @ v


def run_with_gradients(fn, q, k, v, grad, dtype):
    """Output of fn, then the gradients for q, k and v, all in fp32."""
    q, k, v = (x.detach().to(dtype).requires_grad_() for x in (q, k, v))
    out = fn(q, k, v)
    grads = torch.autograd.grad(out, (q, k, v), grad.to(dtype))
    return [x.detach().float() for x in (out, *grads)]


def check_gradients(q, k, v, mask=None, dropout_p=0.0):
    """Same criterion as check_fp16, for the output and the three gradients."""
    import attn_cuda
    from attn import FlashAttention

    grad = torch.randn_like(q)
    torch.manual_seed(1)
    seed = int(torch.randint(2**63 - 1, ()))  # what FlashAttention is about to draw
    factors = attn_cuda.dropout_mask(q, dropout_p, seed)
    torch.manual_seed(1)
    flash = FlashAttention(dropout_p=dropout_p).train()

    def naive(q, k, v):
        return naive_with_dropout(q, k, v, mask, factors)

    results = run_with_gradients(
        lambda q, k, v: flash(q, k, v, mask), q, k, v, grad, torch.float16
    )
    naive_results = run_with_gradients(naive, q, k, v, grad, torch.float16)
    refs = run_with_gradients(naive, q, k, v, grad, torch.float32)

    # With one key, dq and dk are exactly 0. Naive finds 0, but the kernel uses O as rounded to
    # fp16, so it finds that rounding error instead. From about 8 keys on, naive is worse.
    # The bound: O is off by at most 2^-11 of its value, which reaches dq and dk through
    # D = sum(grad * O), then a product with k or q, and the division by sqrt(64).
    atol = dict.fromkeys(("out", "dq", "dk", "dv"), 1e-6)
    fewest_keys = q.size(2) if mask is None else mask.sum(dim=-1).min()
    if 0 < fewest_keys < 8:
        d_error = 2**-11 * (grad.float() * refs[0]).abs().sum(dim=-1, keepdim=True)
        atol["dq"] += (d_error * k.float().abs().amax(dim=-2, keepdim=True)).max() / 8
        atol["dk"] += (d_error * q.float().abs()).sum(dim=-2).max() / 8

    for name, x, x_naive, ref in zip(
        ("out", "dq", "dk", "dv"), results, naive_results, refs
    ):
        if ref.numel() == 0:
            continue
        error, naive_error = (x - ref).abs(), (x_naive - ref).abs()
        assert error.max() <= 2 * naive_error.max() + atol[name], name
        assert error.mean() <= 2 * naive_error.mean() + atol[name], name


@pytest.mark.parametrize("dropout_p", [0.0, 0.1])
@pytest.mark.parametrize("mask_kind", MASKS)
@pytest.mark.parametrize("N", SEQ_LENS)
def test_gradient_error_at_most_twice_naive(N, mask_kind, dropout_p):
    q, k, v = make_inputs(N, torch.float16)
    check_gradients(q, k, v, make_mask(mask_kind, N), dropout_p)


def test_gradients_with_first_key_tiles_entirely_masked():
    q, k, v = make_inputs(400, torch.float16)
    mask = (torch.arange(400, device="cuda") >= 300).expand(2, 400)
    check_gradients(q, k, v, mask, dropout_p=0.1)


def test_masked_keys_get_no_gradient():
    from attn import FlashAttention

    q, k, v = (x.requires_grad_() for x in make_inputs(200, torch.float16))
    mask = make_mask("random", 200)
    out = FlashAttention()(q, k, v, mask)
    _, dk, dv = torch.autograd.grad(out, (q, k, v), torch.randn_like(out))
    hidden = (~mask[:, None, :, None]).expand_as(dk)
    assert (dk[hidden] == 0).all() and (dv[hidden] == 0).all()
    assert (dk[~hidden] != 0).any() and (dv[~hidden] != 0).any()


def test_gradients_of_transposed_inputs():
    from attn import FlashAttention

    q, k, v = make_inputs(100, torch.float16)
    grad = torch.randn_like(q)
    expected = run_with_gradients(FlashAttention(), q, k, v, grad, torch.float16)

    def from_vit_layout(q, k, v):  # (B, N, H, d), as in a ViT
        return FlashAttention()(*(x.transpose(1, 2) for x in (q, k, v))).transpose(1, 2)

    transposed = (x.transpose(1, 2).contiguous() for x in (q, k, v, grad))
    results = run_with_gradients(from_vit_layout, *transposed, torch.float16)
    for result, x in zip(results, expected):
        assert torch.equal(result.transpose(1, 2), x)


def test_dropout_mask():
    import attn  # noqa: F401
    import attn_cuda

    q = torch.empty(2, 3, 500, 64, device="cuda", dtype=torch.float16)
    factors = attn_cuda.dropout_mask(q, 0.1, 1234)
    dropped = factors == 0
    # 1.5 million draws: the standard deviation of the mean is 0.00025
    assert abs(dropped.float().mean() - 0.1) < 0.0015
    assert abs(factors.mean() - 1) < 0.002
    # no row, column or head is treated differently
    assert dropped.float().mean(dim=-1).max() < 0.2
    assert dropped.float().mean(dim=-2).max() < 0.2
    # two heads, or two seeds, agree as often as independent draws: 0.9^2 + 0.1^2
    other = attn_cuda.dropout_mask(q, 0.1, 1235) == 0
    assert abs((dropped == other).float().mean() - 0.82) < 0.003
    assert abs((dropped[0, 0] == dropped[1, 2]).float().mean() - 0.82) < 0.005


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
    from attn import FlashAttention
    from bench import peak_memory

    small, large = (peak_memory(FlashAttention, N, batch=2) for N in (2048, 4096))
    assert large < 2.2 * small  # it would be 4 times more with P in memory


def test_unsupported_features_fail_loudly():
    from attn import FlashAttention

    q, k, v = make_inputs(16, torch.float32)
    with pytest.raises(NotImplementedError):
        FlashAttention(dropout_p=0.1).train()(q, k, v)
    with pytest.raises(NotImplementedError):
        FlashAttention()(q.requires_grad_(), k, v).sum().backward()
    q, k, v = make_inputs(16, torch.float16)
    with pytest.raises(RuntimeError, match="dropout_p must be in"):
        FlashAttention(dropout_p=1.0).train()(q, k, v)
