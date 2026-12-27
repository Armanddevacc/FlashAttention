"""Phase 0: does everything run on this machine? Stops at the first problem, with the reason."""

import torch
import torch.nn.functional as F

from application.attention import make_attention, plug_attention
from application.cityscapes import CityscapesVal
from application.commands.equivalence import errors, reference_fp32
from application.network import load_model, segment
from application.runlog import environment, seed_everything


def add_arguments(parser):
    parser.add_argument("--data", required=True, help="directory holding the two Cityscapes zip files")
    parser.add_argument("--model", default="cityscapes-large")


def check(condition: bool, message: str) -> None:
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        raise SystemExit(1)


def run(args):
    print(environment())
    check(torch.cuda.is_available(), "a GPU is visible")
    device = torch.device("cuda")
    seed_everything()

    q, k, v = (torch.randn(1, 6, 300, 64, device=device, dtype=torch.float16) for _ in range(3))
    reference = reference_fp32(q, k, v)
    naive_error = errors(make_attention("naive")(q, k, v), reference)
    flash_error = errors(make_attention("flash")(q, k, v), reference)  # fails here if the extension is not built
    check(flash_error["max"] <= 2 * naive_error["max"], f"flash kernel is as accurate as naive fp16 {flash_error} {naive_error}")

    image, target = CityscapesVal(args.data, limit=1)[0]
    size = (512, 1024)  # H, W: smallest of our resolutions
    x = F.interpolate(image[None].float().to(device) / 255, size=size, mode="bilinear", antialias=True)

    network = load_model(args.model, size).to(device)  # fp32 first: the reference for fp16
    plug_attention(network, make_attention("sdpa"))
    prediction_fp32 = segment(network, x, size)
    network.half()
    predictions = {}
    for name in ("naive", "sdpa", "flash"):
        plug_attention(network, make_attention(name))
        predictions[name] = segment(network, x.half(), size)
    for name, prediction in predictions.items():
        agreement = (prediction == prediction_fp32).float().mean().item()
        print(f"     {name}: {agreement:.4f} of the pixels agree with fp32")
    check(True, "the checkpoint loads and runs in fp16 with the three attentions")
    check(bool(torch.isfinite(x).all()), "inputs are finite")
