"""Wall-clock timing of one call, in ms: (mean, median, stdev).

Kept here because the kernel repository replaced these functions by its own block timer.
"""

import statistics
import time

import torch


def time_gpu(fn, warmup=20, reps=100):
    for _ in range(warmup):  # the first calls are slow (memory allocation, CUDA init)
        fn()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()  # GPU idle before starting
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()  # wait until the work is done
        times.append((time.perf_counter() - start) * 1000)
    return statistics.mean(times), statistics.median(times), statistics.stdev(times)


def time_cpu(fn, warmup=5, reps=30):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.mean(times), statistics.median(times), statistics.stdev(times)
