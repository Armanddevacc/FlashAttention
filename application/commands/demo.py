"""Comparison video: each attention at the highest resolution it affords under the latency budget.

The resolutions come from the measured latency results (phase 1), not from a guess.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from application.attention import BACKENDS, label, make_attention, plug_attention
from application.budget import pick_resolutions
from application.cityscapes import FOCUS_CLASSES, NAMES, palette
from application.commands.common import add_runtime_arguments
from application.network import load_model, segment
from application.registry import CHECKPOINTS
from application.runlog import read_results


def add_arguments(parser):
    parser.add_argument("--video", required=True, help="input video file, or a folder of frames")
    parser.add_argument("--fps", type=float, default=17.0, help="playback rate for a folder of frames")
    parser.add_argument("--output", default="demo.mp4")
    parser.add_argument("--model", default="cityscapes-small", choices=sorted(CHECKPOINTS))
    parser.add_argument("--weights")
    parser.add_argument("--budget-ms", type=float, default=100.0, help="100 ms on a T4 is the roadmap's budget")
    parser.add_argument("--left", default="naive", choices=BACKENDS)
    parser.add_argument("--right", default="flash", choices=BACKENDS)
    parser.add_argument("--max-frames", type=int)
    add_runtime_arguments(parser)


# fixed for the whole video, never chosen frame by frame: the horizon, where distant objects are
ZOOM = (0.34, 0.30, 0.66, 0.62)  # left, top, right, bottom as fractions of the frame
FOCUS_IDS = [NAMES.index(n) for n in FOCUS_CLASSES]
TILE = (960, 480)  # width, height of one picture in the video


def overlay(frame: np.ndarray, classes: np.ndarray) -> np.ndarray:
    colors = palette()[np.where(classes == 255, len(palette()) - 1, classes)]
    return (0.4 * frame + 0.6 * colors).astype(np.uint8)


def tile(picture: np.ndarray, text: str, zoom: bool = False) -> np.ndarray:
    import cv2

    if zoom:
        h, w = picture.shape[:2]
        picture = picture[int(ZOOM[1] * h):int(ZOOM[3] * h), int(ZOOM[0] * w):int(ZOOM[2] * w)]
    out = cv2.resize(picture, TILE, interpolation=cv2.INTER_NEAREST if zoom else cv2.INTER_AREA).copy()
    cv2.rectangle(out, (0, 0), (TILE[0], 30), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def compose(frame: np.ndarray, left: np.ndarray, right: np.ndarray, titles: tuple) -> np.ndarray:
    """RGB picture: both segmentations, their zooms, the zoomed image and where they disagree on small classes.
    There is no ground truth on a video: the last picture says who sees something, not who is right."""
    import cv2

    seen_left, seen_right = overlay(frame, left), overlay(frame, right)
    disagreement = (frame * 0.45).astype(np.uint8)
    small_left, small_right = np.isin(left, FOCUS_IDS), np.isin(right, FOCUS_IDS)
    disagreement[small_right & (left != right)] = (0, 255, 0)
    disagreement[small_left & ~small_right] = (255, 140, 0)
    full_left, full_right = seen_left.copy(), seen_right.copy()
    if frame.shape[1] >= TILE[0]:  # outline of the zoomed area, on the full pictures only
        h, w = frame.shape[:2]
        for picture in (full_left, full_right):
            cv2.rectangle(picture, (int(ZOOM[0] * w), int(ZOOM[1] * h)), (int(ZOOM[2] * w), int(ZOOM[3] * h)),
                          (255, 255, 255), 3)
    return np.vstack([
        np.hstack([tile(full_left, titles[0]), tile(full_right, titles[1])]),
        np.hstack([tile(seen_left, titles[0] + "  - zoom", True), tile(seen_right, titles[1] + "  - zoom", True)]),
        np.hstack([tile(frame, "image - zoom   (computed offline, replayed at camera speed)", True),
                   tile(disagreement, f"small classes: green = {titles[1].split()[0]} only, "
                                      f"orange = {titles[0].split()[0]} only", True)]),
    ])


class Panel:
    """One attention: a network built for one resolution, with that attention."""

    def __init__(self, args, name: str, record: dict, device):
        self.label = label(name, args.sdpa_backend)
        self.size = tuple(record["resolution"])
        self.title = (f"{self.label}  {self.size[1]}x{self.size[0]}  "
                      f"{record['latency_ms']['mean']:.0f} ms per image")
        self.device = device
        self.network = load_model(args.model, self.size, args.weights).to(device=device, dtype=torch.float16)
        plug_attention(self.network, make_attention(name, args.sdpa_backend))

    def classes(self, frame_rgb: np.ndarray) -> np.ndarray:
        image = torch.from_numpy(frame_rgb).to(self.device).permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(image, size=self.size, mode="bilinear", antialias=True).half()
        return segment(self.network, x, frame_rgb.shape[:2])[0].cpu().numpy()


def read_frames(source: str, fps: float):
    """(frames per second, iterator of RGB frames) of a video file or of a folder of pictures."""
    import cv2

    path = Path(source)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in (".jpg", ".png"))
        return fps, (cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in files)
    video = cv2.VideoCapture(source)

    def frames():
        while True:
            ok, frame = video.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    return video.get(cv2.CAP_PROP_FPS), frames()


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
        panels.append(Panel(args, name, picks[wanted], device))

    fps, frames = read_frames(args.video, args.fps)
    writer, count = None, 0
    for frame in frames:
        if args.max_frames is not None and count >= args.max_frames:
            break
        left, right = (panel.classes(frame) for panel in panels)
        picture = compose(frame, left, right, (panels[0].title, panels[1].title))
        if writer is None:
            size = (picture.shape[1], picture.shape[0])
            writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        writer.write(cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))
        count += 1
    if writer is None:
        raise SystemExit(f"no frame read from {args.video}")
    writer.release()
    print(f"{count} frames -> {Path(args.output).resolve()}")
