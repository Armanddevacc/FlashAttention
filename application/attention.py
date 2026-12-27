"""The three attentions we compare, and the one place where they are plugged into EoMT.

All three take q, k, v of shape (B, H, N, d) and return (B, H, N, d), like the
modules of `flash-attention-my-version/`.

    naive  separate PyTorch operations (the baseline of the paper), `reference.NaiveAttention`
    sdpa   F.scaled_dot_product_attention with ONE backend forced, so the label is true
    flash  the CUDA kernel behind `attn.FlashAttention` (needs the built extension);
           at the commit in KERNEL_COMMIT it is the authors' one
"""

import importlib
import types

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from application.paths import KERNEL_DIR, put_on_path

BACKENDS = ("naive", "sdpa", "flash")


class SdpaAttention(nn.Module):
    """PyTorch's fused attention. On a T4 only "efficient" (memory-efficient) exists: the
    "flash" backend of PyTorch needs Ampere or newer. The backend is forced, never chosen."""

    KERNELS = {
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "flash": SDPBackend.FLASH_ATTENTION,
        "math": SDPBackend.MATH,
    }

    def __init__(self, backend: str = "efficient"):
        super().__init__()
        self.backend = backend

    def forward(self, q, k, v, key_padding_mask=None):
        mask = None if key_padding_mask is None else key_padding_mask[:, None, None, :]
        with sdpa_kernel(self.KERNELS[self.backend]):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def make_attention(name: str, sdpa_backend: str = "efficient") -> nn.Module:
    if name == "sdpa":
        return SdpaAttention(sdpa_backend)
    put_on_path(KERNEL_DIR)
    if name == "naive":
        return importlib.import_module("reference").NaiveAttention()
    if name == "flash":
        return importlib.import_module("attn").FlashAttention()  # fails if the extension is not built
    raise ValueError(f"unknown attention '{name}', expected one of {BACKENDS}")


def label(name: str, sdpa_backend: str = "efficient") -> str:
    """What to write in a result file or a legend."""
    return f"sdpa-{sdpa_backend}" if name == "sdpa" else name


def attend(module: nn.Module, x: torch.Tensor, attention: nn.Module) -> torch.Tensor:
    """Self-attention of one ViT block (a timm `Attention`) with the given attention.

    Same computation as `EoMT._attn` of the EoMT repository, without the mask and
    RoPE branches that we do not support.
    """
    batch, length, channels = x.shape
    qkv = module.qkv(x).reshape(batch, length, 3, module.num_heads, module.head_dim)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    q, k = module.q_norm(q), module.k_norm(k)
    out = attention(q, k, v)
    return module.proj_drop(module.proj(out.transpose(1, 2).reshape(batch, length, channels)))


def attention_method(attention: nn.Module):
    """A replacement for `EoMT._attn` that runs `attention`. Fails loudly on what it cannot do."""

    def _attn(self, module, x, mask, rope):
        if rope is not None:
            raise NotImplementedError("RoPE backbones (DINOv3) are not supported")
        if mask is not None:
            raise NotImplementedError("attention masks: build EoMT with masked_attn_enabled=False")
        if getattr(module.attn_drop, "p", 0.0) != 0.0:
            raise NotImplementedError("attention dropout is not supported")
        return attend(module, x, attention)

    return _attn


def plug_attention(network: nn.Module, attention: nn.Module) -> None:
    """Make this EoMT instance use `attention` in every block."""
    network._attn = types.MethodType(attention_method(attention), network)


class TimedAttention(nn.Module):
    """Wraps an attention and sums its GPU time, to measure its share of the latency."""

    def __init__(self, attention: nn.Module):
        super().__init__()
        self.attention = attention
        self.events = []

    def forward(self, q, k, v, key_padding_mask=None):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = self.attention(q, k, v, key_padding_mask)
        end.record()
        self.events.append((start, end))
        return out

    def reset(self) -> None:
        self.events.clear()

    def elapsed_ms(self) -> float:
        torch.cuda.synchronize()
        return sum(start.elapsed_time(end) for start, end in self.events)
