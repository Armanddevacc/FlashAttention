"""Page with a time-budget slider, from the results of session E.

    python application/docs/budget_page.py RESULTS_DIR OUTPUT_DIR

At each budget, each attention gets its largest measured size; the page shows the ground truth, both
segmentations, the pixels only one of them gets right, and the IoU at these sizes.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from application.budget import pick_resolutions
from application.cityscapes import IGNORE, palette

SHOWN = (1024, 512)  # size of the pictures in the page


def read(folder: Path) -> list:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def ids(path: Path) -> np.ndarray:
    return np.array(Image.open(path).resize(SHOWN, Image.NEAREST))


def colour(classes: np.ndarray) -> Image.Image:
    return Image.fromarray(palette()[np.where(classes == IGNORE, len(palette()) - 1, classes)])


def difference(image: np.ndarray, truth, naive, flash) -> Image.Image:
    """Darkened image; green where only flash is right, red where only naive is right."""
    out = (image * 0.35).astype(np.uint8)
    valid = truth != IGNORE
    out[valid & (flash == truth) & (naive != truth)] = (0, 230, 0)
    out[valid & (naive == truth) & (flash != truth)] = (255, 40, 40)
    return Image.fromarray(out)


def steps(latency: list) -> list:
    """One entry per budget at which the pair of sizes changes, both attentions having a size."""
    out, previous = [], None
    for budget in sorted({int(np.ceil(r["latency_ms"]["mean"])) for r in latency if r["status"] == "ok"}):
        picks = pick_resolutions(latency, budget)
        if {"naive", "flash"} <= picks.keys():
            pair = tuple(tuple(picks[a]["resolution"]) for a in ("naive", "flash"))
            if pair != previous:
                out.append((budget, picks["naive"], picks["flash"]))
                previous = pair
    return out


def main(results: Path, output: Path):
    latency = [r for r in read(results / "latency") if r["model"] == "large"]
    scores = {(r["attention"], tuple(r["resolution"])): r for r in read(results / "evaluate")
              if r["images"] == 500 and r["status"] == "ok"}
    predictions = results / "predictions"
    stems = sorted(p.stem for p in (predictions / "input").glob("*.jpg"))
    output.mkdir(parents=True, exist_ok=True)
    images = {}
    for stem in stems:
        picture = Image.open(predictions / "input" / f"{stem}.jpg").resize(SHOWN, Image.BILINEAR)
        picture.save(output / f"{stem}_input.jpg", quality=90)
        images[stem] = (np.array(picture), ids(predictions / "truth" / f"{stem}.png"))
        colour(images[stem][1]).save(output / f"{stem}_truth.png")

    data = []
    for budget, naive, flash in steps(latency):
        entry = {"budget": budget}
        sizes = {}
        for name, record in (("naive", naive), ("flash", flash)):
            height, width = record["resolution"]
            sizes[name] = f"{width}x{height}"
            score = scores[("flash", (height, width))]  # same output as naive, checked in the session
            entry[name] = {"size": sizes[name], "ms": round(record["latency_ms"]["mean"]),
                           "miou": score["miou"], "focus": score["focus_miou"], "iou": score["iou"]}
        for stem, (picture, truth) in images.items():
            maps = {}
            for name in ("naive", "flash"):
                maps[name] = ids(predictions / f"{name}_{sizes[name]}" / f"{stem}.png")
                colour(maps[name]).save(output / f"{stem}_{name}_{sizes[name]}.png")
            difference(picture, truth, maps["naive"], maps["flash"]).save(output / f"{stem}_diff_{budget}.png")
        data.append(entry)

    template = (Path(__file__).parent / "budget_page.html").read_text()
    page = template.replace("__DATA__", json.dumps({"steps": data, "images": stems}))
    (output / "index.html").write_text(page)
    print(f"{len(data)} budgets, {len(stems)} images -> {output / 'index.html'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
