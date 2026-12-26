"""
Benchmarks of naive attention against our kernel. Build the extension first, then:

    python bench.py figure8     # speedups, compared with Figure 8 of the paper on a T4
    python bench.py memory      # peak memory of one forward + backward

Figure 5 (A100): python bench.py figure8 --batch 8 --seq-lens 128 256 512 1024 2048 4096

GPU clocks drop as the card heats up, so timing all of naive and then all of flash would compare
two different speeds. Here the variants take turns within each configuration, and the speedup is
computed separately for each round.
"""

import argparse
import csv
import datetime
import os
import statistics
import subprocess
import time
from functools import partial
from pathlib import Path

import authors
import torch
from reference import NaiveAttention

REPO = Path(__file__).resolve().parent.parent

# Figure 8 settings: name -> (use padding mask, dropout probability)
SETTINGS = {
    "no mask, no dropout": (False, 0.0),
    "mask only": (True, 0.0),
    "mask + dropout": (True, 0.1),
}
PASSES = ("forward", "forward + backward")
# flash: our default kernel. flash-<keys per tile>: our first forward, see attn.py
# authors-naive and authors-flash: their own code, see authors.py
VARIANTS = (
    "naive", "flash", "flash-64", "flash-128", "flash-192", "authors-naive", "authors-flash"
)  # fmt: skip

# Speedups over naive on a T4, read off Figure 8 of the paper: (setting, pass) -> N -> speedup
PAPER_T4 = {
    ("no mask, no dropout", "forward"): {128: 2.7, 256: 2.3, 512: 2.4, 1024: 2.3, 2048: 2.5},
    ("mask only", "forward"): {128: 3.5, 256: 3.4, 512: 3.6, 1024: 4.0, 2048: 4.3},
    ("mask + dropout", "forward"): {128: 2.9, 256: 3.6, 512: 4.0, 1024: 4.3, 2048: 4.6},
    ("no mask, no dropout", "forward + backward"): {128: 2.7, 256: 2.2, 512: 1.8, 1024: 1.6, 2048: 1.5},
    ("mask only", "forward + backward"): {128: 3.4, 256: 2.9, 512: 2.9, 1024: 2.9, 2048: 2.8},
    ("mask + dropout", "forward + backward"): {128: 3.8, 256: 3.2, 512: 3.2, 1024: 3.3, 2048: 3.2},
}  # fmt: skip


# --- Measuring ---------------------------------------------------------------------------------


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_calls(fn, reps):
    """Time each of `reps` calls, in ms."""
    times = []
    for _ in range(reps):
        synchronize()  # GPU idle before starting
        start = time.perf_counter()
        fn()
        synchronize()  # wait until the work is done
        times.append((time.perf_counter() - start) * 1000)
    return times


def gpu_state(fn):
    """GPU clock (MHz) and temperature (C) while fn runs: an idle GPU would show other values."""
    if not torch.cuda.is_available():
        return float("nan"), float("nan")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    query = subprocess.Popen(
        [
            "nvidia-smi",
            f"--id={gpu}",
            "--query-gpu=clocks.sm,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    while query.poll() is None:
        fn()
        synchronize()
    clock, temperature = query.stdout.read().split(",")
    return float(clock), float(temperature)


def measure(fns, rounds=5, reps=20, warmup=20):
    """
    Time several functions in turns: name -> function gives name -> measurements.
    "times" has one list per round, "clock" and "temperature" one value per round.
    A function that runs out of memory gets None, and the others are still measured.
    """
    results = {}
    for name, fn in fns.items():
        try:
            # the first calls are slow (memory allocation, CUDA init)
            time_calls(fn, warmup)
            results[name] = {"times": [], "clock": [], "temperature": []}
        except torch.cuda.OutOfMemoryError:
            results[name] = None
    if None in results.values():
        torch.cuda.empty_cache()

    fns = {name: fn for name, fn in fns.items() if results[name] is not None}
    for i in range(rounds):
        # reverse the order every other round, so that no variant always runs first
        for name in list(fns) if i % 2 == 0 else reversed(fns):
            # the previous variant left other data in the caches
            time_calls(fns[name], 3)
            results[name]["times"].append(time_calls(fns[name], reps))
            clock, temperature = gpu_state(fns[name])
            results[name]["clock"].append(clock)
            results[name]["temperature"].append(temperature)
    return results


# --- Figure 8 ----------------------------------------------------------------------------------


def make_attention(variant, dropout_p=0.0):
    if variant == "naive":
        return NaiveAttention(dropout_p=dropout_p)
    if variant == "authors-naive":
        return authors.AuthorsNaive(dropout_p)
    if variant == "authors-flash":
        return authors.AuthorsFlash(dropout_p)
    from attn import FlashAttention  # here, so that naive runs without the extension

    key_tile = None if variant == "flash" else int(variant.removeprefix("flash-"))
    return FlashAttention(dropout_p=dropout_p, key_tile=key_tile)


def make_inputs(batch, heads, N, dtype, device):
    """q, k, v and the incoming gradient, which has the shape of the output."""
    q, k, v, grad = (
        torch.randn(batch, heads, N, 64, dtype=dtype, device=device) for _ in range(4)
    )
    return [x.requires_grad_() for x in (q, k, v)], grad


def adapt_inputs(variant, qkv, grad, mask):
    """The same data in the layout this variant takes: (inputs, grad, mask)."""
    if variant == "authors-naive":
        return authors.naive_inputs(qkv, grad, mask)
    if variant == "authors-flash":
        return authors.flash_inputs(qkv, grad, mask)
    return qkv, grad, mask


def make_mask(batch, N, device):
    # like the authors' benchmark: up to 20 padding tokens per sequence
    lengths = torch.randint(N - 20, N, (batch, 1), device=device)
    return torch.arange(N, device=device) < lengths  # (B, N), True = keep


def forward(attn, qkv, mask):
    with torch.no_grad():
        attn(*qkv, key_padding_mask=mask)


def forward_backward(attn, qkv, mask, grad):
    torch.autograd.grad(attn(*qkv, key_padding_mask=mask), qkv, grad)


def summarize(results, paper):
    """
    One dict per variant. Speedups are over naive, from the median time of each round. The authors'
    kernel is compared with the authors' naive version if it was measured, as in the paper.
    """
    medians = {
        name: [statistics.median(times) for times in result["times"]]
        for name, result in results.items()
        if result is not None
    }
    rows = []
    for name, result in results.items():
        if result is None:
            rows.append({"variant": name, "out_of_memory": True})
            continue
        times = [t for round_times in result["times"] for t in round_times]
        row = {
            "variant": name,
            "median_ms": statistics.median(times),
            "mean_ms": statistics.mean(times),
            "std_ms": statistics.stdev(times),
            "clock_mhz": statistics.mean(result["clock"]),
            "temperature_c": max(result["temperature"]),
        }
        baseline = "naive"
        if name == "authors-flash" and "authors-naive" in results:
            baseline = "authors-naive"
        if name != baseline and baseline in medians:
            speedups = [a / b for a, b in zip(medians[baseline], medians[name])]
            row["baseline"] = baseline
            row["speedup"] = statistics.median(speedups)
            row["speedup_min"] = min(speedups)
            row["speedup_max"] = max(speedups)
            # authors-naive over naive only compares two baselines
            row["paper"] = None if name == "authors-naive" else paper
        rows.append(row)
    return rows


def print_row(row):
    line = (
        f"{row['setting']:20s} {row['pass']:19s} N={row['N']:5d}  {row['variant']:13s} "
    )
    if row.get("out_of_memory"):
        print(line + "out of memory", flush=True)
        return
    line += f"{row['median_ms']:8.3f} ms  {row['clock_mhz']:5.0f} MHz {row['temperature_c']:3.0f} C"
    if "speedup" in row:
        line += f"  x{row['speedup']:.2f} [{row['speedup_min']:.2f}, {row['speedup_max']:.2f}]"
        if row["baseline"] != "naive":
            line += f" over {row['baseline']}"
        if row["paper"]:
            gap = row["speedup"] / row["paper"] - 1
            line += f"  paper x{row['paper']} ({gap:+.0%})"
    print(line, flush=True)


def run_figure8(
    variants, seq_lens, batch=12, heads=12, dtype=torch.float16, device="cuda", **timing
):
    """Every setting, length and pass. Returns one dict per measurement, for write_csv."""
    torch.manual_seed(0)
    # the paper's numbers only hold for its own configuration
    is_paper_config = (
        device == "cuda"
        and "T4" in torch.cuda.get_device_name()
        and (batch, heads) == (12, 12)
    )
    rows = []
    for setting, (use_mask, dropout_p) in SETTINGS.items():
        # train() because dropout is off in eval mode
        modules = {name: make_attention(name, dropout_p).train() for name in variants}
        for N in seq_lens:
            qkv, grad = make_inputs(batch, heads, N, dtype, device)
            mask = make_mask(batch, N, device) if use_mask else None
            inputs = {name: adapt_inputs(name, qkv, grad, mask) for name in variants}
            for pass_name in PASSES:
                fns = {}
                for name, attn in modules.items():
                    x, dout, m = inputs[name]
                    fns[name] = (
                        partial(forward, attn, x, m)
                        if pass_name == "forward"
                        else partial(forward_backward, attn, x, m, dout)
                    )
                paper = PAPER_T4[setting, pass_name].get(N) if is_paper_config else None
                config = {"setting": setting, "pass": pass_name, "N": N}
                for result in summarize(measure(fns, **timing), paper):
                    rows.append({**config, **result})
                    print_row(rows[-1])
    return rows


# --- Memory ------------------------------------------------------------------------------------


def peak_memory(variant, N, batch, heads=12):
    """GPU memory (MB) that one forward + backward needs, on top of q, k, v and the gradient."""
    qkv, grad = make_inputs(batch, heads, N, torch.float16, "cuda")
    qkv, grad, mask = adapt_inputs(variant, qkv, grad, None)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    forward_backward(make_attention(variant), qkv, mask, grad)
    return (torch.cuda.max_memory_allocated() - before) / 2**20


def run_memory(variants, seq_lens, batch):
    """Doubling N should give x2 for flash and x4 for naive."""
    rows = []
    for N in seq_lens:
        for variant in variants:
            rows.append(
                {"N": N, "variant": variant, "peak_mb": peak_memory(variant, N, batch)}
            )
            print(f"N={N:5d}  {variant:13s} {rows[-1]['peak_mb']:8.1f} MB", flush=True)
    return rows


# --- Command line ------------------------------------------------------------------------------


def write_csv(rows, path, info):
    """Write the rows, each with what is needed to know where it comes from."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{**info, **row} for row in rows]
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"written to {path}")


def current_commit():
    return subprocess.run(
        ["git", "-C", str(REPO), "describe", "--always", "--dirty"],
        check=False,  # no commit is better than no results
        capture_output=True,
        text=True,
    ).stdout.strip()


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark naive attention against our kernel"
    )
    parser.add_argument("benchmark", choices=("figure8", "memory"))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--seq-lens", nargs="+", type=int)
    parser.add_argument(
        "--batch", type=int, help="default: 12 for figure8, 2 for memory"
    )
    parser.add_argument(
        "--out", type=Path, help="default: results/<benchmark>_<gpu>.csv"
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("no GPU found")

    gpu = torch.cuda.get_device_name()
    info = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "commit": current_commit(),
        "gpu": gpu,
        "torch": torch.__version__,
        "batch": args.batch or (12 if args.benchmark == "figure8" else 2),
    }
    print("  ".join(f"{key}={value}" for key, value in info.items()))

    if args.benchmark == "figure8":
        rows = run_figure8(
            args.variants or ("naive", "flash", "flash-128"),
            args.seq_lens or (128, 256, 512, 1024, 2048),
            batch=info["batch"],
        )
    else:
        rows = run_memory(
            args.variants or ("naive", "flash"),
            args.seq_lens or (512, 1024, 2048, 4096),
            batch=info["batch"],
        )
    default = REPO / "results" / f"{args.benchmark}_{gpu.replace(' ', '-')}.csv"
    write_csv(rows, args.out or default, info)


if __name__ == "__main__":
    # nvidia-smi and CUDA must number the GPUs the same way, see gpu_state
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    main()
