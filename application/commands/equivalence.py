"""Phase 3: is each fused attention as accurate as naive fp16, at the lengths of our application?

The kernel repository tests stop at N = 1024. Here N goes up to 12 800 (a 2560 x 1280 image).
Reference: the naive attention in fp32, one head at a time to bound its memory.
Criterion of the kernel repository: error at most twice that of naive fp16, on the max and on the mean.
"""

import torch

from application.attention import BACKENDS, label, make_attention
from application.commands.common import add_runtime_arguments, device_and_dtype
from application.runlog import seed_everything, write_result

LENGTHS = (1024, 2048, 4096, 8192, 12800)
HEAD_DIM = 64


def add_arguments(parser):
    parser.add_argument("--lengths", nargs="+", type=int, default=list(LENGTHS))
    parser.add_argument("--heads", type=int, default=6, help="6 = EoMT-S; base has 12, large 16")
    parser.add_argument("--attentions", nargs="+", default=["sdpa", "flash"], choices=BACKENDS[1:])
    add_runtime_arguments(parser)


def reference_fp32(q, k, v):
    naive = make_attention("naive")
    heads = [naive(q[:, h : h + 1].float(), k[:, h : h + 1].float(), v[:, h : h + 1].float()) for h in range(q.shape[1])]
    return torch.cat(heads, dim=1)


def errors(out, reference) -> dict:
    diff = (out.float() - reference).abs()
    return {"max": diff.max().item(), "mean": diff.mean().item()}


def run(args):
    device, dtype = device_and_dtype(args)
    naive = make_attention("naive")
    for length in args.lengths:
        seed_everything()
        q, k, v = (torch.randn(1, args.heads, length, HEAD_DIM, device=device, dtype=dtype) for _ in range(3))
        reference = reference_fp32(q, k, v)
        naive_error = errors(naive(q, k, v), reference)
        for name in args.attentions:
            error = errors(make_attention(name, args.sdpa_backend)(q, k, v), reference)
            # The criterion compares with naive fp16: it means nothing in fp32 (naive is the reference itself).
            passed = None
            if args.dtype == "float16":
                passed = error["max"] <= 2 * naive_error["max"] and error["mean"] <= 2 * naive_error["mean"]
            write_result("equivalence", f"{label(name, args.sdpa_backend)}_N{length}_H{args.heads}", {
                "attention": label(name, args.sdpa_backend),
                "length": length,
                "heads": args.heads,
                "dtype": args.dtype,
                "error": error,
                "naive_fp16_error": naive_error,
                "at_most_twice_naive": passed,
            })
            print(f"N={length:6d} {label(name, args.sdpa_backend):12s} max={error['max']:.2e} mean={error['mean']:.2e}"
                  f"  (naive fp16: {naive_error['max']:.2e} / {naive_error['mean']:.2e})  {'n/a' if passed is None else 'OK' if passed else 'FAIL'}")
