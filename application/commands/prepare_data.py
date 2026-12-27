"""Builds the two Cityscapes zips that the EoMT data module reads, from extracted folders.

Kaggle serves the copies of Cityscapes as folders. Only the train and val splits are packed, without
compression (PNG files are compressed already). The labels kept are the *_gtFine_labelIds.png files.
"""

import os
import zipfile
from pathlib import Path

from application.cityscapes import CityscapesVal

SPLITS = ("train", "val")


def add_arguments(parser):
    parser.add_argument("--data", required=True, help="directory holding leftImg8bit/ and gtFine/, anywhere below it")
    parser.add_argument("--output", required=True, help="directory of the two zips, to pass as --data to train")


def pack(root: Path, pattern: str, output: Path) -> int:
    """Zip root/{train,val}/**/pattern, with paths starting at the name of root. Returns the number of files."""
    partial = output.with_name(output.name + ".partial")  # an interrupted zip is never taken for a finished one
    count = 0
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as archive:
        for split in SPLITS:
            files = sorted((root / split).rglob(pattern))
            if not files:
                raise FileNotFoundError(f"no {pattern} under {root / split}")
            for path in files:
                archive.write(path, path.relative_to(root.parent).as_posix())
            count += len(files)
    os.replace(partial, output)
    return count


def run(args):
    data, output = Path(args.data), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for kind, pattern, name in (
        ("leftImg8bit", "*_leftImg8bit.png", CityscapesVal.IMAGES_ZIP),
        ("gtFine", "*_gtFine_labelIds.png", CityscapesVal.LABELS_ZIP),
    ):
        if (output / name).exists():
            print(f"{output / name} exists, kept")
            continue
        count = pack(CityscapesVal._find_root(data, kind), pattern, output / name)
        print(f"{output / name}: {count} files")
