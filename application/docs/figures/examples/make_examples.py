"""Same-time comparisons on four crops, standard attention against FlashAttention.

    python3 application/docs/figures/examples/make_examples.py

Writes, next to this file, one labelled 2×2 picture per example (for the README) and its four bare
panels (for the poster), from the predictions of session E.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from application.cityscapes import palette  # noqa: E402

PREDICTIONS = ROOT.parent / "results/5_budget_de_temps/donnees/brut/FlashAttention/application/results/predictions"
PANEL = (1200, 600)
FAST = ("896x448", 159, "1024x512", 159)
MID = ("1024x512", 301, "1280x640", 283)
# name: image, crop (x, y, width, height), box around the object, sizes and times; pixels of 2048×1024
EXAMPLES = {
    "1_sign_on_post": ("225", (1345, 236, 280, 140), (1434, 272, 1494, 322), FAST),
    "2_no_entry_sign": ("375", (40, 220, 320, 160), (164, 248, 210, 318), FAST),
    "3_distant_pole": ("000", (1000, 45, 400, 200), (1308, 50, 1362, 238), MID),
    "4_bicycle_between_cars": ("400", (610, 402, 360, 180), (750, 446, 816, 492), FAST),
}


def panel(path, crop, box, photo=False):
    image = Image.open(path)
    if not photo:
        ids = np.array(image.resize((2048, 1024), Image.NEAREST))
        colours = palette()
        image = Image.fromarray(colours[np.where(ids == 255, len(colours) - 1, ids)].astype(np.uint8))
    x, y, w, h = crop
    out = image.crop((x, y, x + w, y + h)).resize(PANEL, Image.LANCZOS if photo else Image.NEAREST).convert("RGB")
    scale = PANEL[0] / w
    x0, y0, x1, y1 = [(v - (x, y)[i % 2]) * scale for i, v in enumerate(box)]
    draw = ImageDraw.Draw(out)
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        length = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
        for start in range(0, int(length), 30):
            ends = [start / length, min(start + 18, length) / length]
            draw.line([(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in ends], fill="white", width=9)
    return out


TITLES = ["Sign on a post", "No-entry sign", "Distant pole", "Bicycle between cars"]
COLUMNS = ["Camera image", "Ground truth", "Standard attention", "FlashAttention"]


def tag(image, text, font):
    """Dark label in the lower left corner of a panel."""
    out = image.copy()
    draw = ImageDraw.Draw(out)
    width = draw.textlength(text, font=font)
    draw.rectangle((0, out.height - 90, width + 36, out.height), fill=(0, 0, 0))
    draw.text((18, out.height - 78), text, fill="white", font=font)
    return out


def combine(rows):
    """The four examples in one picture: a 4×4 grid, and four 2×2 blocks."""
    head, gap = 110, 16
    w, h = PANEL
    bold = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 72, index=1)
    grid = Image.new("RGB", (4 * w + 3 * gap, head + 4 * h + 3 * gap), "white")
    for i, name in enumerate(COLUMNS):
        ImageDraw.Draw(grid).text((i * (w + gap) + w / 2, 20), name, fill="black", font=bold, anchor="ma")
    for k, row in enumerate(rows):
        for i, image in enumerate(row):
            grid.paste(image, (i * (w + gap), head + k * (h + gap)))
    grid.save(HERE / "combined_grid.png")
    bw, bh = 2 * w + gap, 2 * h + gap
    blocks = Image.new("RGB", (2 * bw + 90, 2 * bh + 90), "white")
    for k, row in enumerate(rows):
        for i, image in enumerate(row):
            blocks.paste(image, ((k % 2) * (bw + 90) + (i % 2) * (w + gap), (k // 2) * (bh + 90) + (i // 2) * (h + gap)))
    blocks.save(HERE / "combined_2x2.png")


def main():
    rows = []
    small_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 60)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 40)
    for number, (name, (stem, crop, box, (small, small_ms, large, large_ms))) in enumerate(EXAMPLES.items()):
        panels = {
            "input": panel(PREDICTIONS / "input" / f"{stem}.jpg", crop, box, photo=True),
            "truth": panel(PREDICTIONS / "truth" / f"{stem}.png", crop, box),
            "naive": panel(PREDICTIONS / f"naive_{small}" / f"{stem}.png", crop, box),
            "flash": panel(PREDICTIONS / f"flash_{large}" / f"{stem}.png", crop, box),
        }
        labels = ["Camera image", "Ground truth",
                  f"Standard attention, {small.replace('x', '×')}, {small_ms} ms",
                  f"FlashAttention, {large.replace('x', '×')}, {large_ms} ms"]
        folder = HERE / name
        folder.mkdir(exist_ok=True)
        sheet = Image.new("RGB", (2 * PANEL[0] + 20, 2 * (PANEL[1] + 60) + 10), "white")
        for k, ((key, image), label) in enumerate(zip(panels.items(), labels)):
            image.save(folder / f"{key}.png")
            x, y = (k % 2) * (PANEL[0] + 20), (k // 2) * (PANEL[1] + 70)
            sheet.paste(image, (x, y))
            ImageDraw.Draw(sheet).text((x + 4, y + PANEL[1] + 10), label, fill="black", font=font)
        sheet.save(HERE / f"{name}.png")
        print("written", HERE / f"{name}.png")
        rows.append([tag(panels["input"], TITLES[number], small_font), panels["truth"],
                     tag(panels["naive"], f"{small.replace('x', '×')} · {small_ms} ms", small_font),
                     tag(panels["flash"], f"{large.replace('x', '×')} · {large_ms} ms", small_font)])
    for k, row in enumerate(rows):
        for key, image in zip(("input", "truth", "naive", "flash"), row):
            image.save(HERE / list(EXAMPLES)[k] / f"tagged_{key}.png")
    combine(rows)


if __name__ == "__main__":
    main()
