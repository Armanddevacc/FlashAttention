"""Cityscapes: the 19 evaluation classes and a validation set read straight from the official zips."""

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IGNORE = 255


@dataclass(frozen=True)
class CityscapesClass:
    name: str
    label_id: int  # value in the *_gtFine_labelIds.png files
    color: tuple


# trainId = position in this tuple. Same table as cityscapesScripts / torchvision.datasets.Cityscapes.
CLASSES = (
    CityscapesClass("road", 7, (128, 64, 128)),
    CityscapesClass("sidewalk", 8, (244, 35, 232)),
    CityscapesClass("building", 11, (70, 70, 70)),
    CityscapesClass("wall", 12, (102, 102, 156)),
    CityscapesClass("fence", 13, (190, 153, 153)),
    CityscapesClass("pole", 17, (153, 153, 153)),
    CityscapesClass("traffic light", 19, (250, 170, 30)),
    CityscapesClass("traffic sign", 20, (220, 220, 0)),
    CityscapesClass("vegetation", 21, (107, 142, 35)),
    CityscapesClass("terrain", 22, (152, 251, 152)),
    CityscapesClass("sky", 23, (70, 130, 180)),
    CityscapesClass("person", 24, (220, 20, 60)),
    CityscapesClass("rider", 25, (255, 0, 0)),
    CityscapesClass("car", 26, (0, 0, 142)),
    CityscapesClass("truck", 27, (0, 0, 70)),
    CityscapesClass("bus", 28, (0, 60, 100)),
    CityscapesClass("train", 31, (0, 80, 100)),
    CityscapesClass("motorcycle", 32, (0, 0, 230)),
    CityscapesClass("bicycle", 33, (119, 11, 32)),
)
NAMES = tuple(c.name for c in CLASSES)

# The classes that are small or thin at distance: what higher resolution is expected to help.
# Signs, lights and poles are the roadmap's signalisation; person and rider are the hazards.
FOCUS_CLASSES = ("pole", "traffic light", "traffic sign", "person", "rider")


def label_id_to_train_id() -> np.ndarray:
    lut = np.full(256, IGNORE, dtype=np.uint8)
    for train_id, c in enumerate(CLASSES):
        lut[c.label_id] = train_id
    return lut


def palette() -> np.ndarray:
    """(20, 3) uint8: one colour per train id, black for ignore."""
    colors = np.zeros((len(CLASSES) + 1, 3), dtype=np.uint8)
    colors[: len(CLASSES)] = [c.color for c in CLASSES]
    return colors


class CityscapesVal(Dataset):
    """The 500 validation images, as the two official zips or as already extracted folders.

    `directory` is searched for `leftImg8bit_trainvaltest.zip` and `gtFine_trainvaltest.zip`; if they are not
    there, for the folders `leftImg8bit/val` and `gtFine/val` anywhere below it (the two may be in different
    subfolders, as when a Kaggle notebook has the images and the labels as two datasets).
    Returns (image uint8 (3, H, W), target int64 (H, W) of train ids, IGNORE elsewhere).
    `limit` keeps the first images in sorted order, so a subset is always the same.
    """

    IMAGES_ZIP = "leftImg8bit_trainvaltest.zip"
    LABELS_ZIP = "gtFine_trainvaltest.zip"

    def __init__(self, directory, limit: Optional[int] = None):
        directory = Path(directory)
        self.images_zip, self.labels_zip = directory / self.IMAGES_ZIP, directory / self.LABELS_ZIP
        self.from_zip = self.images_zip.exists() and self.labels_zip.exists()
        if self.from_zip:
            with zipfile.ZipFile(self.images_zip) as z:
                names = sorted(n for n in z.namelist() if n.startswith("leftImg8bit/val/") and n.endswith(".png"))
        else:
            self.image_root, self.label_root = (self._find_root(directory, kind) for kind in ("leftImg8bit", "gtFine"))
            names = sorted(p.relative_to(self.image_root.parent).as_posix()
                           for p in (self.image_root / "val").rglob("*_leftImg8bit.png"))
        if not names:
            raise FileNotFoundError(f"no Cityscapes validation images found under {directory}")
        self.names = names[:limit]
        self.lut = label_id_to_train_id()
        self._zips = None  # opened in each worker, a ZipFile cannot be shared

    @staticmethod
    def _find_root(directory: Path, kind: str) -> Path:
        roots = sorted(p for p in directory.rglob(kind) if (p / "val").is_dir())
        if not roots:
            raise FileNotFoundError(f"no `{kind}/val` folder and no zip under {directory}")
        return roots[0]

    def __len__(self):
        return len(self.names)

    def _read(self, which: int, name: str) -> Image.Image:
        if not self.from_zip:
            root = (self.image_root, self.label_root)[which]
            return Image.open(root.parent / name)
        if self._zips is None:
            self._zips = (zipfile.ZipFile(self.images_zip), zipfile.ZipFile(self.labels_zip))
        return Image.open(io.BytesIO(self._zips[which].read(name)))

    def __getitem__(self, index):
        image_name = self.names[index]
        label_name = image_name.replace("leftImg8bit/", "gtFine/").replace("_leftImg8bit.png", "_gtFine_labelIds.png")
        image = torch.from_numpy(np.array(self._read(0, image_name).convert("RGB"))).permute(2, 0, 1)
        target = torch.from_numpy(self.lut[np.array(self._read(1, label_name))]).long()
        return image, target
