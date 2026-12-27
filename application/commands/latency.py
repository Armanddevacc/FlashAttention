"""Phase 1: latency, memory and share of the attention, per model size, resolution and attention.

Random weights and random pixels: speed does not depend on them. Batch 1, the whole network, fp16.
Timing is `time_gpu` of `application.timing` (20 warm-up calls, 100 timed, synchronised).
"""

import time

import torch

from application.attention import BACKENDS, TimedAttention, label, make_attention, plug_attention
from application.commands.common import CITYSCAPES_SCALES, add_runtime_arguments, device_and_dtype, resolution
from application.network import build_network, sequence_lengths
from application.registry import CITYSCAPES_CLASSES
from application.runlog import result_path, seed_everything, write_result
from application.timing import time_cpu, time_gpu


def add_arguments(parser):
    parser.add_argument("--sizes", nargs="+", default=["small", "base", "large"])
    parser.add_argument("--resolutions", nargs="+", default=list(CITYSCAPES_SCALES), help="WIDTHxHEIGHT")
    parser.add_argument("--attentions", nargs="+", default=list(BACKENDS), choices=BACKENDS)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    add_runtime_arguments(parser)


def attention_share(network, attention, images, reps: int = 20) -> float:
    """Fraction of the wall time spent inside the attention (GPU events around each call)."""
    timed = TimedAttention(attention)
    plug_attention(network, timed)
    for _ in range(3):
        network(images)
    timed.reset()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        network(images)
    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - start) * 1000
    return timed.elapsed_ms() / total_ms


def measure(network, attention, images, args) -> dict:
    on_gpu = images.is_cuda
    plug_attention(network, attention)
    with torch.inference_mode():
        if on_gpu:
            torch.cuda.reset_peak_memory_stats()
        mean, median, std = (time_gpu if on_gpu else time_cpu)(
            lambda: network(images), warmup=args.warmup, reps=args.reps
        )
        record = {
            "status": "ok",
            "latency_ms": {"mean": mean, "median": median, "std": std},
            "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20 if on_gpu else None,
            "attention_share": attention_share(network, attention, images) if on_gpu else None,
        }
    return record


def run(args):
    device, dtype = device_and_dtype(args)
    for size in args.sizes:
        for res_text in args.resolutions:
            height, width = resolution(res_text)
            keys = {name: f"{size}_{label(name, args.sdpa_backend)}_{width}x{height}" for name in args.attentions}
            todo = [n for n in args.attentions if args.force or not result_path("latency", keys[n]).exists()]
            if not todo:
                continue
            seed_everything()
            network = build_network(size, (height, width), CITYSCAPES_CLASSES).to(device=device, dtype=dtype)
            images = torch.rand(1, 3, height, width, device=device, dtype=dtype)
            for name in todo:
                attention = make_attention(name, args.sdpa_backend)
                try:
                    record = measure(network, attention, images, args)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    record = {"status": "oom"}
                path = write_result("latency", keys[name], {
                    "model": size,
                    "attention": label(name, args.sdpa_backend),
                    "resolution": [height, width],
                    "tokens": (height // 16) * (width // 16),
                    "sequence_lengths": list(sequence_lengths(network)),
                    "dtype": args.dtype,
                    **record,
                })
                print(f"{keys[name]}: {record.get('latency_ms', record['status'])}  -> {path}")
            del network, images
            if device.type == "cuda":
                torch.cuda.empty_cache()
