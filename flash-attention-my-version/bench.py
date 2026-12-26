"""
Benchmarks of naive attention against FlashAttention (the authors' kernel). Build the extension first, then:

    python bench.py figure8     # speedups, compared with Figure 8 of the paper on a T4
    python bench.py figure5     # the same for Figure 5, on an A100
    python bench.py tables      # times in ms, compared with the paper's tables, on an A100
    python bench.py memory      # peak memory of one forward + backward

GPU clocks drop as the card heats up, so timing all of naive and then all of flash would compare
two different speeds. Here the variants take turns within each configuration, and the speedup is
computed separately for each round.

The authors' timer (torch.utils.benchmark) waits for the GPU before and after a block of calls, not
around each one, so the CPU launches the next call while the GPU still works on the previous one.
We do the same. For small N, naive is limited by the CPU: it launches dozens of tiny kernels
slower than the GPU runs them. Its time then depends on the machine's CPU, not on the GPU, and such
rows are marked "CPU-bound": do not read their speedup as the kernel's.

Like in the authors' benchmark, only the attention itself is timed (attend), on inputs already in
its own layout (prepare). FlashAttention.forward also converts, so it takes a little longer.
"""

import argparse
import csv
import datetime
import gc
import os
import statistics
import subprocess
import time
from functools import partial
from pathlib import Path

import torch
from reference import NaiveAttention, NaiveMatmulAttention

REPO = Path(__file__).resolve().parent.parent

# Settings of the paper's figures: name -> (use padding mask, dropout probability)
SETTINGS = {
    "no mask, no dropout": (False, 0.0),
    "mask only": (True, 0.0),
    "mask + dropout": (True, 0.1),
}
PASSES = ("forward", "forward + backward")
# naive is the authors' baseline, the one to compare with the paper; naive_matmul is a faster one
VARIANTS = ("naive", "naive_matmul", "flash")

# Speedups over naive on a T4, read off Figure 8 of the paper: (setting, pass) -> N -> speedup
PAPER_T4 = {
    ("no mask, no dropout", "forward"): {128: 2.7, 256: 2.3, 512: 2.4, 1024: 2.3, 2048: 2.5},
    ("mask only", "forward"): {128: 3.5, 256: 3.4, 512: 3.6, 1024: 4.0, 2048: 4.3},
    ("mask + dropout", "forward"): {128: 2.9, 256: 3.6, 512: 4.0, 1024: 4.3, 2048: 4.6},
    ("no mask, no dropout", "forward + backward"): {128: 2.7, 256: 2.2, 512: 1.8, 1024: 1.6, 2048: 1.5},
    ("mask only", "forward + backward"): {128: 3.4, 256: 2.9, 512: 2.9, 1024: 2.9, 2048: 2.8},
    ("mask + dropout", "forward + backward"): {128: 3.8, 256: 3.2, 512: 3.2, 1024: 3.3, 2048: 3.2},
}  # fmt: skip

# The same on an A100, from Figure 5. The paper does not name the pass: forward + backward is
# what the authors' README implies.
PAPER_A100 = {
    ("no mask, no dropout", "forward + backward"): {128: 2.0, 256: 2.2, 512: 2.5, 1024: 2.2, 2048: 2.1, 4096: 2.0},
    ("mask only", "forward + backward"): {128: 2.6, 256: 2.7, 512: 3.9, 1024: 3.8, 2048: 4.1, 4096: 4.2},
    ("mask + dropout", "forward + backward"): {128: 2.2, 256: 2.2, 512: 4.1, 1024: 4.0, 2048: 4.2, 4096: 4.3},
}  # fmt: skip

# Tables 9, 11, 12, 14, 18 and 20 of the paper, in ms, on an A100-SXM4-40GB:
# (setting, pass, variant) -> one time per length in A100_LENS
A100_LENS = (128, 256, 512, 1024, 2048, 4096)
PAPER_A100_MS = {
    ("no mask, no dropout", "forward", "naive"): (0.21, 0.22, 0.43, 1.27, 4.32, 16.47),
    ("no mask, no dropout", "forward", "flash"): (0.08, 0.09, 0.18, 0.68, 2.40, 8.42),
    ("no mask, no dropout", "forward + backward", "naive"): (0.67, 0.70, 1.18, 3.67, 13.22, 50.44),
    ("no mask, no dropout", "forward + backward", "flash"): (0.31, 0.31, 0.73, 2.29, 7.64, 30.09),
    ("mask only", "forward", "naive"): (0.30, 0.30, 0.63, 1.93, 7.08, 27.45),
    ("mask only", "forward", "flash"): (0.03, 0.04, 0.17, 0.68, 2.28, 8.40),
    ("mask only", "forward + backward", "naive"): (0.80, 0.81, 2.08, 7.23, 27.51, 107.58),
    ("mask only", "forward + backward", "flash"): (0.32, 0.30, 0.83, 2.37, 7.95, 30.77),
    ("mask + dropout", "forward", "naive"): (0.36, 0.34, 0.78, 2.54, 9.33, 36.33),
    ("mask + dropout", "forward", "flash"): (0.04, 0.06, 0.21, 0.82, 2.85, 10.41),
    ("mask + dropout", "forward + backward", "naive"): (0.84, 0.86, 2.35, 8.29, 31.75, 124.19),
    ("mask + dropout", "forward + backward", "flash"): (0.43, 0.41, 0.95, 2.55, 9.56, 37.49),
}  # fmt: skip


def table_speedups():
    """Speedups that the paper's own times give: (setting, pass) -> N -> speedup"""
    return {
        (setting, pass_name): {
            N: naive / flash
            for N, naive, flash in zip(
                A100_LENS, times, PAPER_A100_MS[setting, pass_name, "flash"]
            )
        }
        for (setting, pass_name, variant), times in PAPER_A100_MS.items()
        if variant == "naive"
    }


# What the paper measured: the GPU, the configuration and the numbers to compare with
EXPERIMENTS = {
    "figure8": {
        "gpu": "T4",
        "batch": 12,
        "heads": 12,
        "seq_lens": (128, 256, 512, 1024, 2048),
        "speedups": PAPER_T4,
        "times": {},
    },
    "figure5": {
        "gpu": "A100",
        "batch": 8,
        "heads": 12,
        "seq_lens": A100_LENS,
        "speedups": PAPER_A100,
        "times": {},
    },
    "tables": {
        "gpu": "A100",
        "batch": 16,
        "heads": 8,
        "seq_lens": A100_LENS,
        "speedups": table_speedups(),
        "times": {
            key: dict(zip(A100_LENS, times)) for key, times in PAPER_A100_MS.items()
        },
    },
}


# --- Measuring ---------------------------------------------------------------------------------


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_block(fn, reps):
    """Mean time of one call, in ms, over `reps` calls in a row, as the authors' timer does it."""
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        synchronize()  # GPU idle before starting
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        synchronize()  # wait until the work is done
        return (time.perf_counter() - start) * 1000 / reps
    finally:
        if gc_was_enabled:
            gc.enable()


def time_launch(fn, reps=5):
    """
    Median time, in ms, that the CPU needs to launch one call, without waiting for its result.
    The GPU is idle before each call: with a full queue, launching would wait for the GPU.
    """
    times = []
    for _ in range(reps):
        synchronize()
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    synchronize()
    return statistics.median(times)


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
    "times", "launch", "clock" and "temperature" have one value per round.
    A function that runs out of memory gets None, and the others are still measured.
    """
    results = {}
    for name, fn in fns.items():
        try:
            # the first calls are slow (memory allocation, CUDA init)
            for _ in range(warmup):
                fn()
            synchronize()
            results[name] = {
                "times": [],
                "launch": [],
                "clock": [],
                "temperature": [],
            }
        except torch.cuda.OutOfMemoryError:
            results[name] = None
    if None in results.values():
        torch.cuda.empty_cache()

    fns = {name: fn for name, fn in fns.items() if results[name] is not None}
    for i in range(rounds):
        # reverse the order every other round, so that no variant always runs first
        for name in list(fns) if i % 2 == 0 else reversed(fns):
            # first, because the previous variant left other data in the caches
            results[name]["launch"].append(time_launch(fns[name]))
            results[name]["times"].append(time_block(fns[name], reps))
            clock, temperature = gpu_state(fns[name])
            results[name]["clock"].append(clock)
            results[name]["temperature"].append(temperature)
    return results


# --- Speed -------------------------------------------------------------------------------------


def make_attention(variant, dropout_p=0.0):
    if variant == "naive":
        return NaiveAttention(dropout_p=dropout_p)
    if variant == "naive_matmul":
        return NaiveMatmulAttention(dropout_p=dropout_p)
    from attn import FlashAttention  # here, so that naive runs without the extension

    return FlashAttention(dropout_p=dropout_p)


def make_inputs(batch, heads, N, dtype, device):
    """q, k, v and the incoming gradient, which has the shape of the output."""
    q, k, v, grad = (
        torch.randn(batch, heads, N, 64, dtype=dtype, device=device) for _ in range(4)
    )
    return [x.requires_grad_() for x in (q, k, v)], grad


def adapt_inputs(attn, qkv, grad, mask):
    """The same data in the layout this module computes on: (inputs, grad, mask)."""
    if isinstance(attn, NaiveMatmulAttention):  # it computes on q, k and v as they are
        x, mask = attn.prepare(*qkv, mask)
        return x, grad, mask
    grad = grad.transpose(1, 2)
    if isinstance(attn, NaiveAttention):
        grad = grad.contiguous()
    else:  # without the padding
        grad = grad.flatten(0, 1) if mask is None else grad[mask]
    with torch.no_grad():
        x, mask = attn.prepare(*qkv, mask)
    return x.requires_grad_(), grad, mask


def make_mask(batch, N, device):
    # like the authors' benchmark: up to 20 padding tokens per sequence
    lengths = torch.randint(N - 20, N, (batch, 1), device=device)
    return torch.arange(N, device=device) < lengths  # (B, N), True = keep


def forward(attn, qkv, mask):
    with torch.no_grad():
        attn.attend(qkv, mask)


def forward_backward(attn, qkv, mask, grad):
    torch.autograd.grad(attn.attend(qkv, mask), qkv, grad)


def summarize(results, paper):
    """
    One dict per variant. Median, mean and std are over the rounds, and so are the speedups over
    naive. Only flash is compared with the paper, and it also gets its speedup over naive_matmul.
    cpu_bound: launching takes most of the time, so the GPU waits for the CPU.
    """
    rows = []
    for name, result in results.items():
        if result is None:
            rows.append({"variant": name, "out_of_memory": True})
            continue
        times = result["times"]
        median, launch = statistics.median(times), statistics.median(result["launch"])
        row = {
            "variant": name,
            "median_ms": median,
            "mean_ms": statistics.mean(times),
            "std_ms": statistics.stdev(times),
            "launch_ms": launch,
            "cpu_bound": launch > 0.8 * median,
            "clock_mhz": statistics.mean(result["clock"]),
            "temperature_c": max(result["temperature"]),
        }
        if name != "naive" and results.get("naive"):
            speedups = [a / b for a, b in zip(results["naive"]["times"], times)]
            row["speedup"] = statistics.median(speedups)
            row["speedup_min"] = min(speedups)
            row["speedup_max"] = max(speedups)
            if name == "flash":
                row["paper"] = paper
        if name == "flash" and results.get("naive_matmul"):
            row["speedup_over_matmul"] = statistics.median(
                a / b for a, b in zip(results["naive_matmul"]["times"], times)
            )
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
    line += f"  launch {row['launch_ms']:.3f} ms"
    if row["cpu_bound"]:
        line += " CPU-bound"
    if row.get("paper_ms"):
        # the paper gives the mean of 100 calls
        gap = row["mean_ms"] / row["paper_ms"] - 1
        line += f"  mean {row['mean_ms']:.3f}, paper {row['paper_ms']} ms ({gap:+.0%})"
    if "speedup" in row:
        line += f"  x{row['speedup']:.2f} [{row['speedup_min']:.2f}, {row['speedup_max']:.2f}]"
        if row.get("paper"):
            gap = row["speedup"] / row["paper"] - 1
            line += f"  paper x{row['paper']:.1f} ({gap:+.0%})"
    if "speedup_over_matmul" in row:
        line += f"  over matmul x{row['speedup_over_matmul']:.2f}"
    print(line, flush=True)


def run_speed(
    variants,
    seq_lens,
    batch,
    heads,
    dtype=torch.float16,
    device="cuda",
    paper_speedups=None,
    paper_times=None,
    **timing,
):
    """
    Every setting, length and pass. Returns one dict per measurement, for write_csv.
    paper_speedups and paper_times have the format of EXPERIMENTS; leave them out when the GPU or
    the configuration is not the paper's.
    """
    torch.manual_seed(0)
    paper_speedups = paper_speedups or {}
    paper_times = paper_times or {}
    rows = []
    for setting, (use_mask, dropout_p) in SETTINGS.items():
        # train() because dropout is off in eval mode
        modules = {name: make_attention(name, dropout_p).train() for name in variants}
        for N in seq_lens:
            qkv, grad = make_inputs(batch, heads, N, dtype, device)
            mask = make_mask(batch, N, device) if use_mask else None
            inputs = {
                name: adapt_inputs(attn, qkv, grad, mask)
                for name, attn in modules.items()
            }
            # 100 calls like the paper, fewer for long sequences, which would take minutes
            block = {"reps": 100 if N <= 512 else 20, **timing}
            for pass_name in PASSES:
                fns = {}
                for name, attn in modules.items():
                    x, dout, m = inputs[name]
                    fns[name] = (
                        partial(forward, attn, x, m)
                        if pass_name == "forward"
                        else partial(forward_backward, attn, x, m, dout)
                    )
                paper = paper_speedups.get((setting, pass_name), {}).get(N)
                config = {"setting": setting, "pass": pass_name, "N": N}
                for result in summarize(measure(fns, **block), paper):
                    key = (setting, pass_name, result["variant"])
                    paper_ms = paper_times.get(key, {}).get(N)
                    if paper_ms:
                        result["paper_ms"] = paper_ms
                    rows.append({**config, **result})
                    print_row(rows[-1])
    return rows


# --- Memory ------------------------------------------------------------------------------------


def peak_memory(variant, N, batch, heads=12):
    """GPU memory (MB) that one forward + backward needs, on top of q, k, v and the gradient."""
    qkv, grad = make_inputs(batch, heads, N, torch.float16, "cuda")
    attn = make_attention(variant)
    qkv, grad, mask = adapt_inputs(attn, qkv, grad, None)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    forward_backward(attn, qkv, mask, grad)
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


def cpu_model():
    """The times for small N depend on it."""
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:  # not Linux
        return "unknown"
    names = [line.split(":", 1)[1].strip() for line in lines if "model name" in line]
    return names[0] if names else "unknown"


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark naive attention against FlashAttention"
    )
    parser.add_argument("benchmark", choices=(*EXPERIMENTS, "memory"))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--seq-lens", nargs="+", type=int)
    parser.add_argument(
        "--batch", type=int, help="default: the paper's, or 2 for memory"
    )
    parser.add_argument(
        "--out", type=Path, help="default: results/<benchmark>_<gpu>.csv"
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("no GPU found")

    gpu = torch.cuda.get_device_name()
    experiment = EXPERIMENTS.get(args.benchmark, {"batch": 2, "heads": 12})
    info = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "commit": current_commit(),
        "gpu": gpu,
        "cpu": cpu_model(),
        "torch": torch.__version__,
        "batch": args.batch or experiment["batch"],
        "heads": experiment["heads"],
    }
    print("  ".join(f"{key}={value}" for key, value in info.items()))

    if args.benchmark in EXPERIMENTS:
        # the paper's numbers only hold for its own GPU and configuration
        comparable = experiment["gpu"] in gpu and info["batch"] == experiment["batch"]
        rows = run_speed(
            args.variants or VARIANTS,
            args.seq_lens or experiment["seq_lens"],
            batch=info["batch"],
            heads=info["heads"],
            paper_speedups=experiment["speedups"] if comparable else None,
            paper_times=experiment["times"] if comparable else None,
        )
    else:
        rows = run_memory(
            args.variants or VARIANTS,
            args.seq_lens or (512, 1024, 2048, 4096),
            batch=info["batch"],
        )
    default = REPO / "results" / f"{args.benchmark}_{gpu.replace(' ', '-')}.csv"
    write_csv(rows, args.out or default, info)


if __name__ == "__main__":
    # nvidia-smi and CUDA must number the GPUs the same way, see gpu_state
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    main()
