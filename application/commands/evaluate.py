"""Phase 2: IoU per class on the Cityscapes validation set, for each input resolution.

The image is resized to the resolution, the network sees it whole (no sliding window: the number of tokens
grows with the resolution, which is the point), the prediction is resized back to the 2048 x 1024 labels.
"""

import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from application.attention import BACKENDS, label, make_attention, plug_attention
from application.cityscapes import FOCUS_CLASSES, IGNORE, NAMES, CityscapesVal
from application.commands.common import CITYSCAPES_SCALES, add_runtime_arguments, device_and_dtype, resolution
from application.metrics import ConfusionMatrix
from application.network import load_model, segment
from application.registry import CHECKPOINTS
from application.runlog import result_path, seed_everything, write_result


def add_arguments(parser):
    parser.add_argument("--data", required=True, help="directory holding the two Cityscapes zip files")
    parser.add_argument("--model", required=True, choices=sorted(CHECKPOINTS))
    parser.add_argument("--weights", help="weight file, required for models we trained ourselves")
    parser.add_argument("--attention", default="sdpa", choices=BACKENDS)
    parser.add_argument("--resolutions", nargs="+", default=list(CITYSCAPES_SCALES), help="WIDTHxHEIGHT")
    parser.add_argument("--limit", type=int, help="first N validation images only (smoke test)")
    parser.add_argument("--workers", type=int, default=2)
    add_runtime_arguments(parser)


def evaluate(network, loader, device, dtype, size: tuple) -> ConfusionMatrix:
    confusion = ConfusionMatrix(len(NAMES), IGNORE, device)
    for image, target in loader:
        image, target = image.to(device), target.to(device)
        x = F.interpolate(image.float() / 255, size=size, mode="bilinear", antialias=True).to(dtype)
        confusion.update(segment(network, x, target.shape[-2:]), target)
    return confusion


def run(args):
    device, dtype = device_and_dtype(args)
    attention_label = label(args.attention, args.sdpa_backend)
    loader = DataLoader(CityscapesVal(args.data, args.limit), batch_size=1, num_workers=args.workers)
    for res_text in args.resolutions:
        height, width = resolution(res_text)
        key = f"{args.model}_{attention_label}_{width}x{height}" + (f"_first{args.limit}" if args.limit else "")
        if not args.force and result_path("evaluate", key).exists():
            continue
        seed_everything()
        network = load_model(args.model, (height, width), args.weights).to(device=device, dtype=dtype)
        plug_attention(network, make_attention(args.attention, args.sdpa_backend))
        start = time.perf_counter()
        try:
            iou = evaluate(network, loader, device, dtype, (height, width)).iou().tolist()
            record = {"status": "ok", "iou": dict(zip(NAMES, iou))}
            record["miou"] = float(torch.tensor(iou).nanmean())
            record["focus_miou"] = float(torch.tensor([record["iou"][n] for n in FOCUS_CLASSES]).nanmean())
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            record = {"status": "oom"}
        write_result("evaluate", key, {
            "model": args.model,
            "attention": attention_label,
            "resolution": [height, width],
            "tokens": (height // 16) * (width // 16),
            "images": len(loader.dataset),
            "seconds": time.perf_counter() - start,
            "dtype": args.dtype,
            **record,
        })
        print(f"{key}: {record.get('miou', record['status'])}")
        del network
        if device.type == "cuda":
            torch.cuda.empty_cache()
