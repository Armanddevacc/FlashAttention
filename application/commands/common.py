"""Arguments and helpers shared by the commands."""

import argparse

import torch

# Cityscapes images are 2048 x 1024. These are its scales 0.5, 0.75, 1 and 1.25, all multiples of the patch size.
CITYSCAPES_SCALES = ("1024x512", "1536x768", "2048x1024", "2560x1280")


def resolution(text: str) -> tuple:
    """'2048x1024' -> (H, W) = (1024, 2048): written width x height, like image sizes usually are."""
    width, height = (int(v) for v in text.lower().split("x"))
    return height, width


def add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16",
                        help="float16 on the T4. float32 only to check the code on a CPU.")
    parser.add_argument("--sdpa-backend", choices=("efficient", "flash", "math"), default="efficient",
                        help="PyTorch backend forced for 'sdpa'. On a T4 only 'efficient' exists.")
    parser.add_argument("--force", action="store_true", help="redo measurements that already have a result file")


def device_and_dtype(args) -> tuple:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device, getattr(torch, args.dtype)
