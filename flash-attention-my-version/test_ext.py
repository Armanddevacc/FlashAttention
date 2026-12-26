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


def test_a4_features_fail_loudly():
    from attn import FlashAttention

    q, k, v = make_inputs(16, torch.float16)
    with pytest.raises(NotImplementedError):
        FlashAttention(dropout_p=0.1).train()(q, k, v)
    with pytest.raises(NotImplementedError):
        FlashAttention()(q.requires_grad_(), k, v).sum().backward()
    FlashAttention(dropout_p=0.1).eval()(q, k, v)  # no dropout in eval mode
