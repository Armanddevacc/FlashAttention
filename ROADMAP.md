# FlashAttention project roadmap

We are reproducing FlashAttention (Dao et al., 2022) with our own CUDA kernel, then using it for sign and hazard segmentation on dashcam video. Armand does the kernel and the paper's benchmarks, Titouan the application, and both the demo.

## Rules that keep the two tracks independent

**One interface.** Both modules take the same arguments and return the same shape, so swapping them is a one-line change:

`forward(q, k, v, key_padding_mask=None)`, with `dropout_p` set in the constructor
- `q, k, v`: `(B, H, N, d)`; output: `(B, H, N, d)`
- `key_padding_mask`: bool `(B, N)`, `True` = keep
- dropout applies only in training mode

**The two versions.**
- *Naive* is Algorithm 0 in the paper: compute S = QKᵀ, then P = softmax(S), then O = PV, writing S and P to GPU memory each time. `NaiveAttention` in `reference.py` already does this.
- *Flash* is Algorithm 1: the same result computed block by block, without ever writing S or P to GPU memory.

**What the kernel must support:** self-attention, head size d = 64, fp16.
- *Why d = 64:* Figures 5 and 8 both use it, and so does BERT-large (1024 / 16 heads). Block sizes depend on d, so each extra head size means more tuning. It costs Titouan nothing: standard ViT-Small (384 / 6 heads) and ViT-Base (768 / 12 heads) already have d = 64.
- *Why fp16:* the paper measures in fp16, and the T4 has no native support for the alternative, bf16.
- *Extra for BERT (A6):* dropout, backward, and sentences of different lengths packed together without padding.
- *Why no causal mask or block-sparse attention:* causal masks are for text generation (GPT), not ViT or BERT. Block-sparse is a separate, approximate algorithm. Either can be added later if there is time.

**SDPA** is short for `F.scaled_dot_product_attention`, PyTorch's built-in attention function. It computes the same result as naive, but picks one of several internal implementations depending on the GPU. Titouan uses it as a stand-in until our kernel is ready.
- One of those implementations is FlashAttention, but it needs a newer GPU than the T4 (Ampere or later). On a T4, PyTorch uses another one.
- So record which one ran, and label these results "SDPA", never "Flash".

## Targets from the paper

The first two tables give speedup over naive, read off the charts, so they are approximate.

**T4 (Figure 8):** batch 12, 12 heads, d = 64, fp16

| | N=128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|
| Forward, no mask or dropout | 2.7 | 2.3 | 2.4 | 2.3 | 2.5 |
| Forward, mask only | 3.5 | 3.4 | 3.6 | 4.0 | 4.3 |
| Forward, mask + dropout | 2.9 | 3.6 | 4.0 | 4.3 | 4.6 |
| Forward + backward, no mask or dropout | 2.7 | 2.2 | 1.8 | 1.6 | 1.5 |
| Forward + backward, mask only | 3.4 | 2.9 | 2.9 | 2.9 | 2.8 |
| Forward + backward, mask + dropout | 3.8 | 3.2 | 3.2 | 3.3 | 3.2 |

**A100 (Figure 5):** batch 8, 12 heads, d = 64. The paper does not state the pass; the official README implies forward + backward.

| | N=128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|
| No mask or dropout | 2.0 | 2.2 | 2.5 | 2.2 | 2.1 | 2.0 |
| Mask only | 2.6 | 2.7 | 3.9 | 3.8 | 4.1 | 4.2 |
| Mask + dropout | 2.2 | 2.2 | 4.1 | 4.0 | 4.2 | 4.3 |

**A100 absolute times (Tables 18 and 20):** batch 16, 8 heads, d = 64, no mask or dropout, in ms. This is a different setup from Figure 5, so the ratios differ.

| | N=128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|
| PyTorch, forward | 0.21 | 0.22 | 0.43 | 1.27 | 4.32 | 16.47 |
| Flash, forward | 0.08 | 0.09 | 0.18 | 0.68 | 2.40 | 8.42 |
| PyTorch, forward + backward | 0.67 | 0.70 | 1.18 | 3.67 | 13.22 | 50.44 |
| Flash, forward + backward | 0.31 | 0.31 | 0.73 | 2.29 | 7.64 | 30.09 |

**Headline target, BERT-large against the MLPerf 1.1 record (Table 1):** time to reach 72.0% masked-word accuracy on 8×A100-80GB, averaged over 10 runs

| | Minutes |
|---|---|
| Nvidia MLPerf 1.1 | 20.0 ± 1.5 |
| FlashAttention | 17.4 ± 1.4 |

That is 1.15× faster. Our goal is the same result: beat Nvidia's published result by 15%. Only about 6% of it is speed, see A6.

**What "match" means for the figures:** each speedup within 10% of the paper. Report every bar, including misses, with an explanation. This is demanding for a first kernel, because the authors started from Nvidia's optimised code. So also time the official `flash-attention-1.0.9` on the same GPU, if it builds: if it misses the paper's number too, the cause is the setup, not our kernel.

**Keeping the baseline faithful to 2022:**
- Follow the authors' own baseline, `attention_ref` in `flash-attention-1.0.9/benchmarks/benchmark_flash_attention.py`: separate PyTorch operations for product, mask, softmax, dropout and product. Never use SDPA as the baseline.
- Do not use a naive version handwritten in CUDA as the baseline. Its matrix products would probably be slower than the Nvidia library PyTorch calls, which would inflate our speedup.
- Newer PyTorch or CUDA versions may still change the timings. On the A100, check our baseline against the absolute times above. If it is more than 10% off, try a PyTorch version from 2022 for the baseline.

## Armand: kernel and benchmarks

**A1. Naive baseline on T4** (can start now)
- Add masking and dropout to `NaiveAttention`, following `attention_ref`.
- Benchmark the three Figure 8 settings, forward and forward + backward, at batch 12. The current notebook uses batch 8 and forward only.
- Record time, spread and peak memory to CSV. Use `bench.py figure8`.
- *Done when:* the naive half of Figure 8 is measured, and any out-of-memory case is recorded.

**A2. Build pipeline**
- Get a trivial CUDA operation compiled on Kaggle and callable from PyTorch:
  - `attn.cu`: the kernel
  - `attn_api.cpp`: checks the tensors, launches the kernel, and exposes it to Python with pybind11
  - `attn.py`: a `torch.autograd.Function` (forward and backward) wrapped in the module
  - a new `setup.py` using `CUDAExtension`
- This is the approach of the [C++ extension tutorial](https://docs.pytorch.org/pytorch_sphinx_theme/advanced/cpp_extension.html). That page is an old copy, so follow its structure but not its older calls (`.data<>()`, `ctx.saved_variables`; use `ctx.saved_tensors`). The [current tutorial](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html) registers operations with `TORCH_LIBRARY` instead. We keep pybind11 because it should work both on Kaggle and in the 2022 environment that A6 needs.
- Check first that Kaggle's CUDA compiler (13.0) and its PyTorch build have the same major CUDA version.
- *Done when:* a fresh Kaggle session can clone, build and call it from one notebook cell.

**A3. Forward kernel**, one step at a time, each tested against naive:
1. Untiled attention in fp32, to learn the CUDA basics.
2. Tiling with the running softmax (Algorithm 1 in the paper), still fp32.
3. fp16 inputs with fp32 softmax accumulation, then tuning of block sizes for the T4's 64 KB of shared memory.
4. Padding mask.
- *Done when:* the error against an fp32 reference is at most twice that of naive fp16 (the official repo's test criterion), including when N is not a multiple of the block size. Then plot the forward, no-dropout bars.

**A4. Backward kernel**
- Recompute attention block by block instead of storing the N×N matrix, and connect it to autograd.
- Add dropout last: backward must regenerate exactly the same random mask as forward.
- *Done when:* gradients for q, k and v match naive to the same tolerance, memory grows linearly with N, and Figure 8 is complete.

**A5. A100**
- Rebuild, retune block sizes, and repeat with the Figure 5 settings, plus the Table 18 and 20 settings to check absolute times. Prepare everything on the T4 first to limit paid GPU time.
- *Done when:* our Figure 5 is next to the paper's.

**A6. BERT-large, 15% faster than MLPerf 1.1** (the headline result)

MLPerf is a speed competition: model, data, starting checkpoint and target accuracy are fixed, and the score is the training time. Both training codes are public PyTorch, so we write no BERT ourselves. Batch size: 8 × 56 = 448.

| Version | Code | Image |
|---|---|---|
| `nvidia` | [Nvidia, MLPerf 1.1](https://github.com/mlcommons/training_results_v1.1/tree/main/NVIDIA/benchmarks/bert/implementations/pytorch), the record to beat | `nvcr.io/nvidia/pytorch:21.09-py3` |
| `flash` | [The FlashAttention authors, MLPerf 2.0](https://github.com/mlcommons/training_results_v2.0/tree/main/HazyResearch/benchmarks/bert/implementations/pytorch) | `nvcr.io/nvidia/pytorch:22.04-py3` |

**We run only `flash`, and compare it with Nvidia's published logs.** The paper's two numbers also come from different machines (Nvidia's own server and an Azure one). There is no third version with our kernel, since ours is now the authors'.

**The 15% is mostly not speed.** Both teams published the logs of 10 runs, and they give the numbers of Table 1 (20.0 and 17.3 minutes). `bert_results.py` splits them:

| | nvidia | flash | Ratio |
|---|---|---|---|
| Sequences per second | 2308 | 2453 | **1.063×** |
| Samples needed to reach 72.0% | 2.78M | 2.55M | 1.088× |
| Minutes | 20.0 | 17.3 | 1.155× |

- The kernel cannot change how many samples are needed. The learning rate (3.5e-4 for Nvidia, 3.75e-4 for the authors) and chance can.
- Even the 6% is not all attention: the authors also compute the last layer only for the tokens needed, and fuse the MLP and the dropout + LayerNorm. PyTorch is newer too.
- So expect about 1.06× in the short runs. That is a success, not a failure to reach 1.15×.

Steps, all in `run_bert.sh` (settings are at the top of the file):
1. Rent an **8×A100-SXM4-80GB outside China** (Google Drive, which holds the data, is blocked there), with the `flash` image, `--shm-size=32g` and 300 GB of disk. Run `check flash`: GPUs free, NVLink working, enough shared memory. If it fails, delete the machine and take another.
2. `build flash`, then `data flash`. We use one text chunk in 10, about 15.7M samples; a run reads at most 4.5M. The published runs used all the text: say so in the report. This should not affect the speed, since the chunks are spread evenly.
3. `speed flash 2`. Check that the first evaluation is near 0.37, as in all 20 published logs, and compare the speed with the authors' 2453 sequences per second:
   - Close to it: the machine performs like theirs, so comparing with Nvidia's published 2308 is reasonable.
   - Far from it: the machine is different. Run `build nvidia` and `speed nvidia 2` on it too (`nvidia` image), or conclude nothing about the gain.
4. `train flash 5`. Copy `results/bert/` before deleting the machine.

**Budget** at about $9 per hour for 8×A100-SXM4-80GB on Vast.ai (December 2026, from per-GPU prices), counting 2 minutes of start-up per run:

| | 5 runs | 10 runs |
|---|---|---|
| Building (guess) | 0.75 h | 0.75 h |
| Preparing the data (guess) | 1.5 h | 1.5 h |
| 2 short runs | 0.2 h | 0.2 h |
| Full runs | 1.6 h | 3.2 h |
| Total | 4.1 h, **$37** | 5.7 h, **$51** |
| With 50% margin | 6.1 h, **$55** | 8.5 h, **$77** |

Bandwidth and storage are extra. Preparing the data on a cheap machine first (same commands, with `PACK=1`) and copying it would save about $13, for more handling.

Watch out for:
- **The baseline is not from our machine.** The expected gain in speed is only 6%, and another CPU, cooling or power limit can change the speed as much. Write "compared with Nvidia's published result", never "on the same machine".
- **Take 80 GB GPUs, not 40 GB.** The published results used 80 GB. The 40 GB model has the same computing power but slower memory (about 1,555 against 2,039 GB/s), so its times cannot be compared with theirs. It may also be too small for `nvidia`: our estimate, from the length of real sequences (about 200 tokens on average, not 512): 30 to 35 GB for `nvidia`, which stores the attention matrices, and 18 to 23 GB for `flash`. `ACCUM=2` halves the batch in memory, but is slower, so it can only be compared with runs that use it too.
- Runs vary by about ±1.5 minutes and the gap is 2.7. With 5 runs against Nvidia's 10, the uncertainty on the gap is about ±0.8 minutes.
- The authors' submission has the race condition on dQ (no `__syncthreads()` before `smem_dq.store`). It still reached 72.0% in all 10 published runs. Run it unmodified, and say so.
- The paper gives a learning rate of 3.75e-3, but the authors' configuration uses 3.75e-4. Use the configuration.

**Results (27 December 2026, 8×A100-SXM4-80GB on Vast.ai).** Mean ± standard deviation of the full runs; all of them reached 72.0%:

| | Runs | Sequences per second | Samples needed | Minutes |
|---|---|---|---|---|
| `flash`, all the text (`results/bert/`) | 5 | 2479 ± 56 | 2.73 ± 0.25M | 18.4 ± 1.7 |
| `flash`, one text chunk in 10 (`results/bert_tenth_of_text/`) | 3 | 2470 ± 19 | 2.95 ± 0.09M | 19.9 ± 0.5 |
| `flash`, published by the authors | 10 | 2453 ± 38 | 2.55 ± 0.19M | 17.3 ± 1.3 |
| `nvidia`, published | 10 | 2308 ± 41 | 2.78 ± 0.29M | 20.0 ± 1.8 |

- Compared with Nvidia's published result, the speed is 1.07× (the authors: 1.06×) and the time to 72.0% is 1.09× faster (the authors: 1.155×).
- The speed is well established. The gain in time is not: with 5 runs that vary this much, chance is not excluded, and our mean is also compatible with the authors'.
- The 5 runs used the same training files as the published ones: all 4320 match the MD5 sums that come with the authors' code. The first runs used 432 files, from one text chunk in 10. They needed more samples, but the difference is not proven either.
- A 4th run on a tenth of the text stopped at 900k samples, for an unknown reason. It is not counted.

- *Done when:* `flash` reaches 72.0%, and its mean, spread, speed and samples are next to both published results.
- *Fallback:* the short runs of step 3 only. They show the speedup but not the time to reach 72.0%, so say so.

## Titouan: application

**T1. Data and model** (can start now)
- Choose a dashcam segmentation dataset with traffic signs. Candidates to check for licence, size and hazard classes: BDD100K, Mapillary Vistas, Cityscapes.
- Use a small pretrained ViT with a light segmentation head and an `attention=` option following the shared interface.
- Settle early what "hazard" means as a list of labelled classes.
- *Done when:* a small subset can be overfitted.

**T2. Train with naive and with SDPA**
- Same seed and settings for both. Report mIoU, per-class IoU for signs and hazards, time per step and memory.
- *Done when:* both reach similar mIoU. Attention is exact in both, so a real gap means a bug.

**T3. Resolution against latency**
- With 16-pixel patches, 512×512 gives 1,024 tokens and 1024×1024 gives 4,096. Attention cost grows 16× between them, so this is where Flash should matter.
- Measure latency and mIoU at several resolutions, retraining or fine-tuning at each one.
- *Done when:* we have a plot of mIoU against latency for naive and SDPA.

**T4. Swap in our kernel**
- Inference needs only A3; training needs A4.
- *Done when:* the same checkpoint gives matching predictions with naive and with our kernel, and T3 has a third curve.

## Together: demo

- Fix the time limit first, for example 100 ms per frame on a T4. For each attention type, find the highest resolution that fits, then show both side by side on the same video.
- Measure the whole pipeline: decoding, preprocessing, model and display. If attention is a small part of it, the resolution gain will be small; report that honestly.
- Start with a recorded video. Move to a live feed only once that works.
- *Done when:* the side-by-side video shows latency, resolution and at least one sign or hazard that only the higher resolution catches, backed by the per-class IoU.

## Order and handoffs

```
A1 -> A2 -> A3 -> A4 -> A5 -> A6
             |
             v
T1 -> T2 -> T3 -> T4 -> demo
```

The main handoff is **A3 to T4**: the forward kernel is enough for the demo, so it does not have to wait for the backward pass.

## If time runs short

Drop in this order: live feed (keep recorded video), Figure 5 on A100, full BERT runs (keep the short ones), all BERT, dropout in the kernel, backward kernel.

BERT needs the backward kernel and dropout, so it is the first big result at risk if A4 is late.

**Minimum result worth presenting:** a correct forward kernel, the forward no-dropout part of Figure 8 on T4, and the recorded-video demo.

## Main risks

| Risk | Response |
|---|---|
| Backward kernel takes too long | The demo depends only on forward; train with naive or SDPA |
| Our kernel is correct but misses the 10% target | Compare with official 1.0.9; report the gap and profile it |
| Free GPU sessions expire | Script the build; save results and checkpoints outside the session |
| A100 cost or access | Do the full BERT runs only if the short ones work |
| 2022 training code no longer builds | Use the original images; `run_bert.sh build` stops if the result does not import |
| Kaggle gives two T4s | Benchmark on one only and record its name with each result |

## To settle between you

- The course deadline, then dates for each milestone.
- Who pays for the A100s: about $115 for the 8-GPU runs, or school or cloud credits. Ask your teacher early.
- The demo's time limit per frame, and which GPU runs it.
