import types

import pytest
import torch
from torch import nn

from application.attention import SdpaAttention, attend, attention_method, label, make_attention


def qkv(batch=2, heads=3, length=37, dim=64, dtype=torch.float32):
    torch.manual_seed(0)
    return tuple(torch.randn(batch, heads, length, dim, dtype=dtype) for _ in range(3))


def test_naive_and_sdpa_give_the_same_result():
    q, k, v = qkv()
    torch.testing.assert_close(make_attention("naive")(q, k, v), SdpaAttention("math")(q, k, v), rtol=1e-5, atol=1e-5)


def test_padding_mask_is_the_same_in_naive_and_sdpa():
    q, k, v = qkv()
    mask = torch.rand(2, 37) > 0.4
    mask[:, 0] = True
    torch.testing.assert_close(
        make_attention("naive")(q, k, v, mask), SdpaAttention("math")(q, k, v, mask), rtol=1e-5, atol=1e-5
    )


def test_labels_say_which_sdpa_backend_ran():
    assert label("sdpa", "efficient") == "sdpa-efficient"
    assert label("naive") == "naive"


def stub_block_attention(channels=24, heads=3):
    torch.manual_seed(0)
    return types.SimpleNamespace(
        qkv=nn.Linear(channels, 3 * channels), proj=nn.Linear(channels, channels), num_heads=heads,
        head_dim=channels // heads, q_norm=nn.Identity(), k_norm=nn.Identity(), proj_drop=nn.Identity(),
        attn_drop=nn.Dropout(0.0),
    )


def test_attend_is_multi_head_self_attention():
    module = stub_block_attention()
    x = torch.randn(2, 11, 24)
    heads = module.qkv(x).reshape(2, 11, 3, 3, 8).permute(2, 0, 3, 1, 4)
    expected = module.proj(
        torch.nn.functional.scaled_dot_product_attention(*heads).transpose(1, 2).reshape(2, 11, 24)
    )
    torch.testing.assert_close(attend(module, x, SdpaAttention("math")), expected, rtol=1e-5, atol=1e-5)


def test_the_patch_refuses_what_it_cannot_do():
    method = attention_method(SdpaAttention("math"))
    module, x = stub_block_attention(), torch.randn(1, 4, 24)
    with pytest.raises(NotImplementedError):
        method(None, module, x, torch.ones(1, 4, 4, dtype=torch.bool), None)
    with pytest.raises(NotImplementedError):
        method(None, module, x, None, torch.zeros(1))
    module.attn_drop = nn.Dropout(0.1)
    with pytest.raises(NotImplementedError):
        method(None, module, x, None, None)
