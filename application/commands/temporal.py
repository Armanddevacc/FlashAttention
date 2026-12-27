"""Plan B: attention over T frames at once. A systems benchmark, no training and no accuracy.

T frames of 640 x 640 (1 600 tokens each) are one sequence of 1 600 * T tokens through the blocks of a ViT
(random weights, no position embedding: speed and memory do not depend on them). This is the case where the
N x N matrix of the naive attention stops fitting in memory.
"""

import torch

from application.attention import BACKENDS, attend, label, make_attention
from application.commands.common import add_runtime_arguments, device_and_dtype
from application.network import build_network
from application.registry import CITYSCAPES_CLASSES, PATCH_SIZE
from application.runlog import result_path, seed_everything, write_result
from application.timing import time_cpu, time_gpu


def add_arguments(parser):
    parser.add_argument("--size", default="small", choices=("small", "base", "large"))
    parser.add_argument("--frames", nargs="+", type=int, default=[1, 2, 4, 8, 12, 16])
    parser.add_argument("--frame-size", type=int, default=640, help="side of a square frame; 640 is the EoMT COCO size")
    parser.add_argument("--attentions", nargs="+", default=list(BACKENDS), choices=BACKENDS)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    add_runtime_arguments(parser)


def run_blocks(blocks, x, attention):
    """The ViT blocks as EoMT runs them, on a token sequence x (1, N, C)."""
    for block in blocks:
        x = x + block.ls1(attend(block.attn, block.norm1(x), attention))
        x = x + block.ls2(block.mlp(block.norm2(x)))
    return x


def run(args):
    device, dtype = device_and_dtype(args)
    tokens_per_frame = (args.frame_size // PATCH_SIZE) ** 2
    seed_everything()
    blocks = build_network(args.size, (args.frame_size, args.frame_size), CITYSCAPES_CLASSES).encoder.backbone.blocks
    blocks = blocks.to(device=device, dtype=dtype)
    channels = blocks[0].attn.qkv.in_features
    for frames in args.frames:
        length = frames * tokens_per_frame
        x = torch.randn(1, length, channels, device=device, dtype=dtype)
        for name in args.attentions:
            key = f"{args.size}_{label(name, args.sdpa_backend)}_T{frames}_{args.frame_size}"
            if not args.force and result_path("temporal", key).exists():
                continue
            attention = make_attention(name, args.sdpa_backend)
            try:
                with torch.inference_mode():
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    mean, median, std = (time_gpu if device.type == "cuda" else time_cpu)(
                        lambda: run_blocks(blocks, x, attention), warmup=args.warmup, reps=args.reps
                    )
                record = {
                    "status": "ok",
                    "latency_ms": {"mean": mean, "median": median, "std": std},
                    "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
                }
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                record = {"status": "oom"}
            write_result("temporal", key, {
                "kind": "systems benchmark: random weights, T frames as one sequence",
                "model": args.size,
                "attention": label(name, args.sdpa_backend),
                "frames": frames,
                "frame_size": args.frame_size,
                "tokens": length,
                "dtype": args.dtype,
                **record,
            })
            print(f"{key} N={length}: {record.get('latency_ms', record['status'])}")
