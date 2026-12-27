import io
import zipfile

import numpy as np
import torch
from PIL import Image

from application.cityscapes import CLASSES, FOCUS_CLASSES, IGNORE, NAMES, CityscapesVal, label_id_to_train_id, palette


def test_there_are_19_classes_and_the_focus_classes_exist():
    assert len(CLASSES) == 19
    assert set(FOCUS_CLASSES) <= set(NAMES)


def test_label_ids_map_to_train_ids():
    lut = label_id_to_train_id()
    assert lut[7] == 0 and lut[20] == NAMES.index("traffic sign") and lut[33] == 18
    assert lut[0] == IGNORE and lut[255] == IGNORE and lut[29] == IGNORE


def test_palette_has_one_colour_per_class_plus_ignore():
    assert palette().shape == (20, 3)


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def test_validation_set_reads_the_two_zips_without_extracting(tmp_path):
    with zipfile.ZipFile(tmp_path / CityscapesVal.IMAGES_ZIP, "w") as images, zipfile.ZipFile(
        tmp_path / CityscapesVal.LABELS_ZIP, "w"
    ) as labels:
        for split in ("train", "val"):
            for name in ("b", "a"):
                stem = f"{split}/city/city_{name}"
                images.writestr(f"leftImg8bit/{stem}_leftImg8bit.png", png(np.full((4, 6, 3), 9, np.uint8)))
                labels.writestr(f"gtFine/{stem}_gtFine_labelIds.png", png(np.full((4, 6), 20, np.uint8)))
    data = CityscapesVal(tmp_path)
    assert len(data) == 2 and data.names[0].endswith("city_a_leftImg8bit.png")
    image, target = data[0]
    assert image.shape == (3, 4, 6) and image.dtype == torch.uint8
    assert target.shape == (4, 6) and (target == NAMES.index("traffic sign")).all()
    assert len(CityscapesVal(tmp_path, limit=1)) == 1


def test_validation_set_reads_extracted_folders_that_are_in_different_places(tmp_path):
    for root, folder, suffix, array in (
        (tmp_path / "images_dataset", "leftImg8bit", "leftImg8bit", np.full((4, 6, 3), 9, np.uint8)),
        (tmp_path / "labels_dataset" / "nested", "gtFine", "gtFine_labelIds", np.full((4, 6), 20, np.uint8)),
    ):
        for split in ("train", "val"):
            for name in ("b", "a"):
                path = root / folder / split / "city" / f"city_{name}_{suffix}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(png(array))
    data = CityscapesVal(tmp_path)
    assert len(data) == 2 and data.names[0].endswith("city_a_leftImg8bit.png")
    image, target = data[0]
    assert image.shape == (3, 4, 6) and (target == NAMES.index("traffic sign")).all()
