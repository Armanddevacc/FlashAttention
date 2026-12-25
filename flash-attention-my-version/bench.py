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