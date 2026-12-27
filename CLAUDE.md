# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Reproduction of FlashAttention (Dao et al., 2022) with the authors' CUDA kernel, later used for dashcam sign/hazard segmentation. `ROADMAP.md` is the source of truth for scope, milestones (A1–A6 kernel and benchmarks, T1–T4 application), acceptance criteria and the paper's target numbers. Read the relevant milestone before starting work on it.

The kernel is the authors' own (since 26 December 2026). The handwritten one it replaced is in commit `0d47035`; `ROADMAP.md` still describes that plan. The user wants to study the kernel: explain it, but don't modify it unless asked.

## Commands

```bash
# All tests (run from the repo root)
.venv/bin/python -m pytest flash-attention-my-version

# Single test
.venv/bin/python -m pytest flash-attention-my-version/test_attn.py::test_naive_matches_pytorch -v
```

Run the benchmarks (GPU machine only, after the build):

```bash
python3 flash-attention-my-version/bench.py figure8   # or: figure5, tables, memory; see --help
```

Everything for A5 (build, tests, benchmarks) on a rented A100:

```bash
bash flash-attention-my-version/run_a100.sh   # options go to bench.py, e.g. --seq-lens 128 1024
```

BERT-large for A6, on 8 A100s. The commands and settings are at the top of the script:

```bash
bash flash-attention-my-version/run_bert.sh speed flash   # or: build, data, train; nvidia or flash
```

Build the CUDA extension (GPU machine only; the `.so` lands next to `attn.py`):

```bash
cd flash-attention-my-version && python3 setup.py build_ext --inplace
```

`test_ext.py` tests it, and is skipped on machines without a GPU.

## Where code runs

- **Local machine (Mac):** no CUDA. Only CPU code and tests run here.
- **Rented A100 (A5):** the paper used an A100-SXM4-40GB. `run_a100.sh` also times naive with PyTorch 1.12.1, to check the baseline against the paper's absolute times.
- **Kaggle (Tesla T4):** `nvidia_notebook.ipynb` clones the GitHub repo into `/kaggle/working/FlashAttention`, builds, runs pytest, then runs `bench.py`. It contains no measuring code of its own. It only sees code that has been pushed. Kaggle can give two T4s; benchmark on one only.

## Architecture

- `flash-attention-my-version/`: our code. The directory name has hyphens, so it is not an importable package. Modules import each other by bare name (`from reference import NaiveAttention`); pytest handles this, and the notebook adds the directory to `sys.path`.
  - `reference.py`: `NaiveAttention`, both the correctness reference and the speed baseline (the authors' `einsum` version), and `NaiveMatmulAttention`, a faster naive.
  - `bench.py`: the only place where we time anything. `measure` makes the variants (`naive`, `naive_matmul`, `flash`) take turns, because the T4 slows down as it heats up: never time all of naive and then all of flash. Speedups are computed round by round. Like the authors' timer, `time_block` synchronizes around a block of calls, never around each call. Rows marked `cpu_bound` (naive at small N) measure the host CPU, not the GPU. Results go to `results/*.csv` with the commit, GPU, PyTorch version, clock and temperature.
  - `run_bert.sh` and `bert_results.py` (A6): run Nvidia's and the authors' MLPerf code as published, each in its own 2021/2022 image, and summarise the logs. They use neither `csrc/` nor `bench.py`. The plan is to run only `flash` and compare it with Nvidia's published logs (`results/bert/published_mlperf.csv`), so never call that a same-machine comparison. Always report sequences per second next to the minutes to 72.0%: in the published logs, 1.063× of the 1.155× is speed, the rest is fewer samples needed.
  - `csrc/` and `flash_attn_interface.py`: the authors' code at commit `bd60750e` (4 June 2022, Apache 2.0), with one change, the dQ fix below; module `flash_attn_cuda`. `csrc/cutlass` is a git submodule, which `setup.py` downloads if it is missing.
  - `attn.py` (`FlashAttention`) and `reference.py` share three methods: `prepare` converts q, k, v and the mask to the layout the module computes on (the authors' packed one; unchanged for `NaiveMatmulAttention`), `attend` computes, `forward` does both. `bench.py` times `attend` only, as the authors do.
- **Reference version of the paper:** Figure 8 was almost certainly measured with commit `bd60750e` of github.com/Dao-AILab/flash-attention, not 1.0.9. Its backward has a race condition on dQ, which the authors fixed on 25 June with one `__syncthreads()` (`ea38d3d2`). We applied that fix on 27 December 2026; the results recorded before were measured without it. Do not train with `flash` until `test_ext.py`, which now checks dQ, has passed on a GPU. The BERT runs (A6) use the authors' image, still without the fix.
- `flash-attention-1.0.9/`: the authors' official release, for reference only. It is gitignored, so it is absent from fresh clones and from Kaggle. Useful entry points: `attention_ref` in `benchmarks/benchmark_flash_attention.py`, `csrc/flash_attn/src/fmha_{fprop,dgrad}_kernel_1xN*.h`, and `tests/test_flash_attn.py`.

## Constraints that span files

- **Shared interface:** naive and flash modules must be interchangeable: `forward(q, k, v, key_padding_mask=None)`, with `dropout_p` in the constructor. `q, k, v` and the output are `(B, H, N, d)`; the mask is bool `(B, N)` with `True` = keep; dropout applies only in training mode. Flash outputs 0 for the padding, where naive computes a value.
- **FlashAttention v1, not v2:** follow Algorithm 1 of the 2022 paper: outer loop over key tiles, inner loop over query tiles, with O, l and m going back to GPU memory between key tiles. FlashAttention-2 swaps the loops.
- **Kernel scope:** self-attention, d = 64, fp16 (the T4 has no native bf16). No causal mask or block-sparse attention.
- **Baseline:** `naive` follows the authors' `attention_ref` exactly, `einsum` and in-place mask included: with PyTorch 1.12.1 it gives the paper's times within 2% (forward + backward, N >= 1024). Compare only this one with the paper. `naive_matmul` is up to 30% faster there with a mask; report it as a stronger baseline. In `results/naive_matmul_d66f8e1/`, the variant called `naive` is `naive_matmul`. Both use separate PyTorch operations and scale `k` by 1/sqrt(d) before the product, not the N×N scores after it. Never use `F.scaled_dot_product_attention` (SDPA) or a handwritten CUDA naive version as the speed baseline. SDPA is fine for checking correctness.
- **Labelling:** report SDPA results as "SDPA", never "Flash", and record which backend ran.
- **Kernel accuracy test:** error against an fp32 reference must be at most twice that of naive fp16, including when N is not a multiple of the block size.
