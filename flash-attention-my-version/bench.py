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
):
    """
    Time attn_cls in the three Figure 8 settings, forward and forward + backward.
    Returns one dict per measurement, times in ms.
    """
    torch.manual_seed(0)
    rows = []

    for setting, (use_mask, dropout_p) in FIGURE8_SETTINGS.items():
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
