"""The models and checkpoints we use, with the reason for each.

Checkpoints come from the EoMT model zoo (github.com/tue-mps/eomt, model_zoo/dinov2.md).
There is no Cityscapes checkpoint for the small and base sizes, so those two are
fine-tuned by us (`train` command) from the COCO checkpoints.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PATCH_SIZE = 16  # EoMT runs its DINOv2 backbones with 16 x 16 patches
CITYSCAPES_CLASSES = 19


@dataclass(frozen=True)
class Architecture:
    backbone_name: str  # timm name
    num_q: int  # object queries
    num_blocks: int  # last blocks that also see the queries


# num_q and num_blocks are those of the zoo configs: configs/dinov2/coco/panoptic/eomt_{small,base}_640_2x.yaml
# for small and base, configs/dinov2/cityscapes/semantic/eomt_large_1024.yaml for large.
ARCHITECTURES = {
    "small": Architecture("vit_small_patch14_reg4_dinov2", num_q=200, num_blocks=3),
    "base": Architecture("vit_base_patch14_reg4_dinov2", num_q=200, num_blocks=3),
    "large": Architecture("vit_large_patch14_reg4_dinov2", num_q=100, num_blocks=4),
}


@dataclass(frozen=True)
class Checkpoint:
    size: str
    num_classes: int
    trained_img_size: tuple  # (H, W) the weights were trained at: sets the position embedding grid
    hf_repo: Optional[str]  # None: produced by our own training, pass --weights


CHECKPOINTS = {
    "coco-small": Checkpoint("small", 133, (640, 640), "tue-mps/coco_panoptic_eomt_small_640_2x"),
    "coco-base": Checkpoint("base", 133, (640, 640), "tue-mps/coco_panoptic_eomt_base_640_2x"),
    "cityscapes-large": Checkpoint(
        "large", CITYSCAPES_CLASSES, (1024, 1024), "tue-mps/cityscapes_semantic_eomt_large_1024"
    ),
    "cityscapes-small": Checkpoint("small", CITYSCAPES_CLASSES, (1024, 1024), None),
    "cityscapes-base": Checkpoint("base", CITYSCAPES_CLASSES, (1024, 1024), None),
}


def fetch_weights(key: str, weights: Optional[str] = None) -> Path:
    """Local path of the weights of `key`: `weights` if given, else downloaded from Hugging Face."""
    if weights is not None:
        return Path(weights)
    repo = CHECKPOINTS[key].hf_repo
    if repo is None:
        raise ValueError(f"'{key}' is produced by our own training: pass --weights <file>")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, "pytorch_model.bin"))
