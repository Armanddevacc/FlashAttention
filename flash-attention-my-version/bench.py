import math, time, statistics
import torch

def time_gpu(fn, warmup=20, reps=100):
    # 1. Warm-up: the first calls are slow (memory allocation, CUDA init)
    for _ in range(warmup):
        fn()

    times = []
    for _ in range(reps):
        torch.cuda.synchronize()          # 2. GPU idle before starting
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()          # 3. wait until the work is done
        times.append((time.perf_counter() - t0) * 1000)  # in ms

    return statistics.mean(times), statistics.median(times), statistics.stdev(times)




def time_cpu(fn, warmup=5, reps=30):
    for _ in range(warmup):
        fn()

    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)  # in ms

    return statistics.mean(times), statistics.median(times), statistics.stdev(times)


# Figure 8 settings: name -> (use padding mask, dropout probability)
FIGURE8_SETTINGS = {
    "no mask, no dropout": (False, 0.0),
    "mask only": (True, 0.0),
    "mask + dropout": (True, 0.1),
}


def bench_figure8(
    attn_cls,
    seq_lens=(128, 256, 512, 1024, 2048),
    batch=12,
    heads=12,
    d=64,
    dtype=torch.float16,
    device="cuda",
    time_fn=time_gpu,
    settings=tuple(FIGURE8_SETTINGS),
    passes=("forward", "forward + backward"),
):
    """
    Time attn_cls in the three Figure 8 settings, forward and forward + backward.
    Returns one dict per measurement, times in ms.
    settings and passes select what to run, for a kernel that does not support everything yet.
    """
    torch.manual_seed(0)
    rows = []

    for setting in settings:
        use_mask, dropout_p = FIGURE8_SETTINGS[setting]
        attn = attn_cls(dropout_p=dropout_p).train()  # dropout is off in eval mode

        for N in seq_lens:
            q, k, v = (torch.randn(batch, heads, N, d, device=device, dtype=dtype, requires_grad=True) for _ in range(3))
            grad = torch.randn_like(q)  # incoming gradient, same shape as the output

            mask = None
            if use_mask:
                # like the authors' benchmark: up to 20 padding tokens per sequence
                lengths = torch.randint(N - 20, N, (batch, 1), device=device)
                mask = torch.arange(N, device=device) < lengths  # (B, N), True = keep

            def forward():
                with torch.no_grad():
                    attn(q, k, v, key_padding_mask=mask)

            def forward_backward():
                out = attn(q, k, v, key_padding_mask=mask)
                torch.autograd.grad(out, (q, k, v), grad)

            for name, fn in (
                ("forward", forward),
                ("forward + backward", forward_backward),
            ):
                if name not in passes:
                    continue
                mean, median, std = time_fn(fn)
                rows.append(
                    {
                        "setting": setting,
                        "pass": name,
                        "N": N,
                        "mean": mean,
                        "median": median,
                        "std": std,
                    }
                )
                print(
                    f"{setting:20s} {name:19s} N={N:5d}  mean={mean:.3f} ms  "
                    f"median={median:.3f} ms  std={std:.3f} ms"
                )

    return rows


def peak_memory(attn_cls, N, batch=12, heads=12, d=64, dtype=torch.float16):
    """GPU memory (MB) that one forward + backward needs, on top of q, k, v and the gradient."""
    q, k, v = (torch.randn(batch, heads, N, d, device="cuda", dtype=dtype, requires_grad=True) for _ in range(3))
    grad = torch.randn_like(q)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    torch.autograd.grad(attn_cls()(q, k, v), (q, k, v), grad)
    return (torch.cuda.max_memory_allocated() - before) / 2**20


# Speedups over naive on a T4, read off Figure 8 of the paper: (setting, pass) -> N -> speedup
PAPER_T4 = {
    ("no mask, no dropout", "forward"): {128: 2.7, 256: 2.3, 512: 2.4, 1024: 2.3, 2048: 2.5},
    ("mask only", "forward"): {128: 3.5, 256: 3.4, 512: 3.6, 1024: 4.0, 2048: 4.3},
    ("mask + dropout", "forward"): {128: 2.9, 256: 3.6, 512: 4.0, 1024: 4.3, 2048: 4.6},
    ("no mask, no dropout", "forward + backward"): {128: 2.7, 256: 2.2, 512: 1.8, 1024: 1.6, 2048: 1.5},
    ("mask only", "forward + backward"): {128: 3.4, 256: 2.9, 512: 2.9, 1024: 2.9, 2048: 2.8},
    ("mask + dropout", "forward + backward"): {128: 3.8, 256: 3.2, 512: 3.2, 1024: 3.3, 2048: 3.2},
}


def print_speedups(naive_rows, flash_rows):
    """Compare our speedups with the paper's T4 ones, using median times."""
    naive = {(r["setting"], r["pass"], r["N"]): r["median"] for r in naive_rows}
    for r in flash_rows:
        key = (r["setting"], r["pass"], r["N"])
        if key not in naive:
            continue
        paper = PAPER_T4.get(key[:2], {}).get(r["N"])
        print(
            f"{r['setting']:20s} {r['pass']:19s} N={r['N']:5d}  naive={naive[key]:.3f} ms  "
            f"flash={r['median']:.3f} ms  speedup={naive[key] / r['median']:.2f}  paper={paper}"
        )
