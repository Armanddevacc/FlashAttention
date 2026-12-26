# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Reproduction of FlashAttention (Dao et al., 2022) with a handwritten CUDA kernel, later used for dashcam sign/hazard segmentation. `ROADMAP.md` is the source of truth for scope, milestones (A1–A6 kernel and benchmarks, T1–T4 application), acceptance criteria and the paper's target numbers. Read the relevant milestone before starting work on it.

The kernel is written by hand to learn CUDA: explain, review, and build tests or benchmarks around it, but don't write the kernel code unless asked.

## Commands

```bash
# All tests (run from the repo root)
.venv/bin/python -m pytest flash-attention-my-version

# Single test
.venv/bin/python -m pytest flash-attention-my-version/test_attn.py::test_naive_matches_pytorch -v
```

Run the benchmarks (GPU machine only, after the build):

```bash
python3 flash-attention-my-version/bench.py figure8   # or: memory; see --help
```

Build the CUDA extension (GPU machine only; the `.so` lands next to `attn.py`):

```bash
cd flash-attention-my-version && python3 setup.py build_ext --inplace
```

`test_ext.py` tests it, and is skipped on machines without a GPU.

## Where code runs

- **Local machine (Mac):** no CUDA. Only CPU code and tests run here.
- **Kaggle (Tesla T4):** `nvidia_notebook.ipynb` clones the GitHub repo into `/kaggle/working/FlashAttention`, builds, runs pytest, then runs `bench.py`. It contains no measuring code of its own. It only sees code that has been pushed. Kaggle can give two T4s; benchmark on one only.

## Architecture

- `flash-attention-my-version/`: our code. The directory name has hyphens, so it is not an importable package. Modules import each other by bare name (`from reference import NaiveAttention`); pytest handles this, and the notebook adds the directory to `sys.path`.
  - `reference.py`: `NaiveAttention`, both the correctness reference and the speed baseline.
  - `bench.py`: the only place where we time anything. `measure` makes the variants (`naive`, `flash`, `flash-<key_tile>`) take turns, because the T4 slows down as it heats up: never time all of naive and then all of flash. Speedups are computed round by round. Results go to `results/*.csv` with the commit, GPU, PyTorch version, clock and temperature.
  - `csrc/attn.cu` (forward kernels: untiled fp32, tiled fp32, tiled fp16 on tensor cores, and `paper_fp16_kernel`, the default; backward kernel: fp16), `csrc/attn.h` (launch functions), `csrc/attn_api.cpp` (tensor checks and pybind11 binding, module `attn_cuda`), `attn.py` (`autograd.Function` and module). `FlashAttention` picks the kernel from the input type; backward and dropout are fp16 only, and raise `NotImplementedError` in fp32.
  - Dropout is a function of (seed, head, query, key), so the backward only needs the forward's seed. `attn_cuda.dropout_mask` returns the same factors, so tests can give them to naive attention. Changing how one kernel numbers the elements of P means changing all three.
- **Reference version of the paper:** Figure 8 was almost certainly measured with commit `bd60750e` (4 June 2022) of github.com/Dao-AILab/flash-attention, not 1.0.9. `paper_fp16_kernel` follows its forward: 4 warps splitting the keys, K and V in registers, 256 keys per tile on a T4 (128 with dropout or if N <= 128). Its backward has the same tiles as ours, but a race condition on dQ that was fixed on 25 June (`ea38d3d2`): do not copy it.
- `flash-attention-1.0.9/`: the authors' official release, for reference only. It is gitignored, so it is absent from fresh clones and from Kaggle. Useful entry points: `attention_ref` in `benchmarks/benchmark_flash_attention.py`, `csrc/flash_attn/src/fmha_{fprop,dgrad}_kernel_1xN*.h`, and `tests/test_flash_attn.py`.

## Constraints that span files

- **Shared interface:** naive and flash modules must be interchangeable: `forward(q, k, v, key_padding_mask=None)`, with `dropout_p` in the constructor. `q, k, v` and the output are `(B, H, N, d)`; the mask is bool `(B, N)` with `True` = keep; dropout applies only in training mode. `NaiveAttention` does not support the mask or dropout yet (A1).
- **FlashAttention v1, not v2:** follow Algorithm 1 of the 2022 paper: outer loop over key tiles, inner loop over query tiles, with O, l and m going back to GPU memory between key tiles. FlashAttention-2 swaps the loops.
- **Kernel scope:** self-attention, d = 64, fp16 (the T4 has no native bf16). No causal mask or block-sparse attention.
- **Baseline:** follow the authors' `attention_ref`, with separate PyTorch operations, and scale `k` by 1/sqrt(d) before the product, not the N×N scores after it. Never use `F.scaled_dot_product_attention` (SDPA) or a handwritten CUDA naive version as the speed baseline. SDPA is fine for checking correctness.
- **Labelling:** report SDPA results as "SDPA", never "Flash", and record which backend ran.
- **Kernel accuracy test:** error against an fp32 reference must be at most twice that of naive fp16, including when N is not a multiple of the block size.
