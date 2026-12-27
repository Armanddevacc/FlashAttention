"""Build EoMT at any resolution, load a checkpoint into it, turn its outputs into class maps."""

from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from application.paths import EOMT_DIR, put_on_path
from application.registry import ARCHITECTURES, CHECKPOINTS, PATCH_SIZE, fetch_weights


def build_network(size: str, img_size: tuple, num_classes: int):
    """EoMT of `size` for images of exactly `img_size` = (H, W), random weights, masked attention off.

    The position embedding of a ViT has one entry per patch, so the model is tied to its input size.
    `ckpt_path=""` makes the EoMT ViT skip the download of DINOv2 weights (it downloads only when None).
    """
    put_on_path(EOMT_DIR)
    from models.eomt import EoMT
    from models.vit import ViT

    arch = ARCHITECTURES[size]
    encoder = ViT(img_size=img_size, patch_size=PATCH_SIZE, backbone_name=arch.backbone_name, ckpt_path="")
    network = EoMT(
        encoder=encoder,
        num_classes=num_classes,
        num_q=arch.num_q,
        num_blocks=arch.num_blocks,
        masked_attn_enabled=False,
    )
    return network.eval()


def grid_of(img_size: tuple) -> tuple:
    return img_size[0] // PATCH_SIZE, img_size[1] // PATCH_SIZE


def resample_pos_embed(pos: torch.Tensor, old_grid: tuple, new_grid: tuple) -> torch.Tensor:
    """(1, h*w, C) -> (1, H*W, C), bicubic. Same as timm's resample_abs_pos_embed without prefix tokens."""
    if pos.shape[1] != old_grid[0] * old_grid[1]:
        raise ValueError(f"position embedding has {pos.shape[1]} entries, a {old_grid} grid has {old_grid[0] * old_grid[1]}")
    grid = pos.reshape(1, *old_grid, -1).permute(0, 3, 1, 2).float()
    grid = F.interpolate(grid, size=new_grid, mode="bicubic", align_corners=False)
    return grid.permute(0, 2, 3, 1).reshape(1, -1, pos.shape[-1]).to(pos.dtype)


def load_weights(network, path, trained_img_size: tuple, load_class_head: bool = True) -> None:
    """Load an EoMT weight file (a state dict of the Lightning module, keys 'network.*').

    The position embedding is resampled from the grid the weights were trained at to the grid of `network`.
    With load_class_head=False the class head keeps its random init (a new set of classes).
    Fails on any unexpected key and on any missing key other than the class head.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    state = {k.removeprefix("network."): v for k, v in state.items() if k.startswith("network.")}
    if not load_class_head:
        state = {k: v for k, v in state.items() if "class_head" not in k}

    key = "encoder.backbone.pos_embed"
    new_grid = tuple(network.encoder.backbone.patch_embed.grid_size)
    state[key] = resample_pos_embed(state[key], grid_of(trained_img_size), new_grid)

    result = network.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if load_class_head or "class_head" not in k]
    if missing or result.unexpected_keys:
        raise ValueError(f"missing keys: {missing}, unexpected keys: {list(result.unexpected_keys)}")


def load_model(key: str, img_size: tuple, weights: Optional[str] = None):
    """EoMT for `img_size` with the weights of registry entry `key`, ready for inference in fp16."""
    spec = CHECKPOINTS[key]
    network = build_network(spec.size, img_size, spec.num_classes)
    load_weights(network, fetch_weights(key, weights), spec.trained_img_size)
    return network


def export_weights(lightning_checkpoint: Path, output: Path) -> None:
    """Keep only the network weights of one of OUR Lightning checkpoints (a file we trust: it holds
    more than tensors, so it cannot be read with weights_only=True), as a plain state dict."""
    state = torch.load(lightning_checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    torch.save({k: v for k, v in state.items() if k.startswith("network.")}, output)


def semantic_logits(mask_logits: torch.Tensor, class_logits: torch.Tensor) -> torch.Tensor:
    """(B, Q, h, w) and (B, Q, C+1) -> (B, C, h, w). Same as to_per_pixel_logits_semantic of EoMT."""
    return torch.einsum("bqhw, bqc -> bchw", mask_logits.sigmoid(), class_logits.softmax(dim=-1)[..., :-1])


@torch.inference_mode()
def segment(network, images: torch.Tensor, out_size: tuple) -> torch.Tensor:
    """images: float in [0, 1], (B, 3, H, W) with (H, W) the size the network was built for.
    Returns the class of every pixel at `out_size`: (B, *out_size) int64."""
    mask_logits, class_logits = network(images)
    mask_logits = F.interpolate(mask_logits[-1], size=out_size, mode="bilinear")
    return semantic_logits(mask_logits, class_logits[-1]).argmax(dim=1)


def sequence_lengths(network) -> tuple:
    """Tokens seen by the attention: (in the first blocks, in the last blocks that also see the queries)."""
    backbone = network.encoder.backbone
    first = backbone.patch_embed.grid_size[0] * backbone.patch_embed.grid_size[1] + backbone.num_prefix_tokens
    return first, first + network.num_q


def resample_checkpoint(path: Path, trained_img_size: tuple, img_size: tuple, output: Path) -> Path:
    """Copy of an EoMT weight file whose position embedding fits `img_size`. Needed before fine-tuning at
    a new size with the EoMT command line, which loads weights as they are."""
    if output.exists():
        return output
    state = torch.load(path, map_location="cpu", weights_only=True)
    key = "network.encoder.backbone.pos_embed"
    state[key] = resample_pos_embed(state[key], grid_of(trained_img_size), grid_of(img_size))
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output)
    return output
