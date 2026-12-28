"""Segmentations of a fixed set of validation images, by each attention at each resolution.

For the visual comparison: every N-th image (not chosen by hand). Saves the input, the ground truth and
one map of train ids per attention and resolution; colours are applied later, on the Mac.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from application.attention import BACKENDS, label, make_attention, plug_attention
from application.cityscapes import CityscapesVal
from application.commands.common import add_runtime_arguments, device_and_dtype, resolution
from application.network import load_model, segment
from application.paths import RESULTS_DIR


def add_arguments(parser):
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="cityscapes-large")
    parser.add_argument("--attentions", nargs="+", default=["naive", "flash"], choices=BACKENDS)
    parser.add_argument("--resolutions", nargs="+", required=True, help="WIDTHxHEIGHT")
    parser.add_argument("--every", type=int, default=25, help="keep one validation image out of N")
    add_runtime_arguments(parser)


def save(array: torch.Tensor, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.cpu().numpy().astype(np.uint8)).save(path, **({"quality": 90} if path.suffix == ".jpg" else {}))


def run(args):
    device, dtype = device_and_dtype(args)
    data = CityscapesVal(args.data)
    out = RESULTS_DIR / "predictions"
    samples = []
    for index in range(0, len(data), args.every):
        image, target = data[index]
        stem = f"{index:03d}"
        save(image.permute(1, 2, 0), out / "input" / f"{stem}.jpg")
        save(target, out / "truth" / f"{stem}.png")
        samples.append((stem, image[None], target.shape))
    for res_text in args.resolutions:
        height, width = resolution(res_text)
        network = load_model(args.model, (height, width)).to(device=device, dtype=dtype)
        for name in args.attentions:
            plug_attention(network, make_attention(name, args.sdpa_backend))
            for stem, image, shape in samples:
                x = F.interpolate(image.to(device).float() / 255, size=(height, width), mode="bilinear",
                                  antialias=True).to(dtype)
                save(segment(network, x, shape)[0], out / f"{label(name, args.sdpa_backend)}_{width}x{height}" / f"{stem}.png")
        print(f"{width}x{height}: {len(samples)} images")
        del network
        torch.cuda.empty_cache()
