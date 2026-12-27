"""Is naive attention slower on a T4 when N is not a multiple of 8? Self-contained, a few GPU minutes.

N, N + 5 and N + 8 have almost the same amount of work. If only N + 5 is slow, the cause is divisibility.
"""

import math
import statistics
import time

import torch

HEADS, D = 6, 64  # EoMT-small
BASES = (2048, 4608, 8192, 12800)


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


def steps(n):
    """The two matrix products of NaiveMatmulAttention, and the whole attention."""
    q, k, v = (torch.randn(1, HEADS, n, D, device="cuda", dtype=torch.float16) for _ in range(3))
    p = torch.softmax(torch.randn(1, HEADS, n, n, device="cuda", dtype=torch.float16), dim=-1)
    scores = lambda: torch.matmul(q, (k / math.sqrt(D)).transpose(-2, -1))
    return {"q @ k^T": scores,
            "p @ v": lambda: torch.matmul(p, v),
            "attention": lambda: torch.matmul(torch.softmax(scores(), dim=-1), v)}


def main():
    print(torch.__version__, torch.cuda.get_device_name(0))
    lengths = [base + extra for base in BASES for extra in (0, 5, 8)]
    times = {}
    for round_ in range(3):  # every other round backwards: a GPU that heats up does not favour a length
        for n in lengths if round_ % 2 == 0 else reversed(lengths):
            for name, fn in steps(n).items():
                for _ in range(3):
                    fn()
                times.setdefault((n, name), []).extend(timed(fn) for _ in range(10))
            torch.cuda.empty_cache()
    print(f"{'N':>6} {'N%8':>4} " + " ".join(f"{name:>12}" for name in ("q @ k^T", "p @ v", "attention")) + "   vs multiple")
    for base in BASES:
        reference = statistics.median(times[base, "attention"])
        for n in (base, base + 5, base + 8):
            medians = [statistics.median(times[n, name]) for name in ("q @ k^T", "p @ v", "attention")]
            print(f"{n:6d} {n % 8:4d} " + " ".join(f"{m:9.2f} ms" for m in medians) + f"   x{medians[2] / reference:.2f}")


if __name__ == "__main__":
    main()
