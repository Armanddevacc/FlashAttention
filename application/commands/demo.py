"""Side-by-side video: each attention at the highest resolution it affords under the latency budget.

The resolutions come from the measured latency results (phase 1), not from a guess.
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from application.attention import BACKENDS, label, make_attention, plug_attention
from application.budget import pick_resolutions
from application.cityscapes import palette
from application.commands.common import add_runtime_arguments
from application.network import load_model, segment
from application.registry import CHECKPOINTS
from application.runlog import read_results


def add_arguments(parser):
    parser.add_argument("--video", required=True, help="input video file")
    parser.add_argument("--output", default="demo.mp4")
    parser.add_argument("--model", default="cityscapes-small", choices=sorted(CHECKPOINTS))
    parser.add_argument("--weights")
    parser.add_argument("--budget-ms", type=float, default=100.0, help="100 ms on a T4 is the roadmap's budget")
    parser.add_argument("--left", default="naive", choices=BACKENDS)
    parser.add_argument("--right", default="flash", choices=BACKENDS)
    parser.add_argument("--max-frames", type=int)
    add_runtime_arguments(parser)


def overlay(frame: np.ndarray, classes: np.ndarray) -> np.ndarray:
    colors = palette()[np.where(classes == 255, len(palette()) - 1, classes)]
    return (0.5 * frame + 0.5 * colors).astype(np.uint8)


class Panel:
    """One side of the video: a network built for one resolution, with one attention."""

    def __init__(self, args, name: str, size: tuple, device):
        self.label = label(name, args.sdpa_backend)
        self.size = size
        self.device = device
        self.network = load_model(args.model, size, args.weights).to(device=device, dtype=torch.float16)
        plug_attention(self.network, make_attention(name, args.sdpa_backend))

    def render(self, frame_rgb: np.ndarray) -> np.ndarray:
        start = time.perf_counter()
        image = torch.from_numpy(frame_rgb).to(self.device).permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(image, size=self.size, mode="bilinear", antialias=True).half()
        classes = segment(self.network, x, frame_rgb.shape[:2])[0].cpu().numpy()
        out = overlay(frame_rgb, classes)
        torch.cuda.synchronize()
        self.last_ms = (time.perf_counter() - start) * 1000
        return out


def run(args):
    import cv2

    size_name = CHECKPOINTS[args.model].size
    picks = pick_resolutions([r for r in read_results("latency") if r["model"] == size_name], args.budget_ms)
    device = torch.device("cuda")
    panels = []
    for name in (args.left, args.right):
        wanted = label(name, args.sdpa_backend)
        if wanted not in picks:
            raise SystemExit(f"no measured resolution of '{wanted}' fits {args.budget_ms} ms: run the latency command first")
        panels.append(Panel(args, name, tuple(picks[wanted]["resolution"]), device))

    video = cv2.VideoCapture(args.video)
    fps = video.get(cv2.CAP_PROP_FPS)
    width, height = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * width, height))
    count = 0
    while args.max_frames is None or count < args.max_frames:
        ok, frame_bgr = video.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        sides = []
        for panel in panels:
            side = cv2.cvtColor(panel.render(frame), cv2.COLOR_RGB2BGR)
            text = f"{panel.label}  {panel.size[1]}x{panel.size[0]}  {panel.last_ms:.0f} ms (resize + model + colours)"
            cv2.putText(side, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            sides.append(side)
        writer.write(np.hstack(sides))
        count += 1
    writer.release()
    print(f"{count} frames -> {Path(args.output).resolve()}")
