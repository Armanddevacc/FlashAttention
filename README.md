# FlashAttention, reproduced and put to work

![Road scene segmented at about 300 ms per image: standard attention at 1024×512 on the left, FlashAttention at 1280×640 on the right](application/docs/figures/demo.gif)

**Same time per image on a T4, about 300 ms:** standard attention (left) affords a 1024×512 image, FlashAttention
(right) 1280×640, which raises mIoU on Cityscapes validation from 79.8 to 81.4. Bottom right: where the two differ on
small classes (green = flash only, orange = standard only). Excerpt computed offline, on a
[Cityscapes](https://www.cityscapes-dataset.com/) demo sequence without ground truth.

![Four crops comparing camera image, ground truth, standard attention and FlashAttention at the same time per image](application/docs/figures/examples/combined_grid_anonymized.png)

In each row both get the same time, and FlashAttention's larger input finds what is in the dashed box. These are four
of the clearest cases in 20 validation images, not typical ones. The licence plate is blurred.

Images from the [Cityscapes dataset](https://www.cityscapes-dataset.com/) (M. Cordts et al., *The Cityscapes Dataset
for Semantic Urban Scene Understanding*, CVPR 2016), for non-commercial research use.

Deep Learning course project by Armand Coiffe and Titouan Brunel. We re-measure the speedups of
[FlashAttention](https://arxiv.org/abs/2205.14135) (Dao et al., 2022) on two GPUs and on BERT-large, then use it
in a road-scene segmentation model.

**Start with the [poster](poster/poster.pdf)**, which summarises the method and the results.

FlashAttention computes exact attention block by block, without ever writing the N×N score matrix to GPU memory.
The output is the same as standard attention, up to rounding. The gain is in speed and memory.

The CUDA kernel is the authors' own (commit `bd60750e`, June 2022), with their later fix for a race condition in the
backward pass. The benchmarks, tests and application around it are ours.

## Results

All speedups are over standard attention written as separate PyTorch operations, the paper's baseline.

### Attention alone

Forward + backward, fp16, head size 64, 12 heads. Paper values are read off its charts, so they are approximate.

| Speedup | A100 40 GB, N = 4096 | Paper | T4, N = 2048 | Paper |
|---|---|---|---|---|
| No mask, no dropout | 2.3× | 2.0× | 1.9× | 1.5× |
| Mask only | 4.6× | 4.2× | 3.3× | 2.8× |
| Mask + dropout | 4.8× | 4.3× | 3.3× | 3.2× |

- **Memory:** at N = 4096 and batch 2, the peak is 73 MB instead of 3,120 MB. It grows linearly with N.
- **Largest miss:** the forward pass alone on the T4 with mask and dropout, 3.1× against 4.6× in the paper (N = 2048).
- The A100 results were measured before the race condition fix, the T4 results after it.

Data: [`results/`](results/) for the A100, [`nvidia_notebook.ipynb`](nvidia_notebook.ipynb) for the T4.

### BERT-large to 72.0% accuracy, on 8 A100 80 GB

| | Nvidia, published | Authors, published | Our runs |
|---|---|---|---|
| Runs | 10 | 10 | 5 |
| Sequences per second | 2,308 | 2,453 | 2,479 |
| Minutes | 20.0 ± 1.8 | 17.3 ± 1.3 | 18.4 ± 1.7 |

We ran the authors' MLPerf code unmodified and compared it with published logs, so the machines differ. The 1.07×
gain in sequences per second matches the authors' (1.06×). The gain in minutes could still be chance.

Data: branch [`bert-results`](https://github.com/Armanddevacc/FlashAttention/tree/bert-results/results/bert).

### Road-scene segmentation

Time per 2048×1024 image on a T4, with the EoMT segmenter in three sizes:

| ms | Standard | Flash | PyTorch SDPA |
|---|---|---|---|
| EoMT-S | 624 | 404 | **170** |
| EoMT-B | 1,321 | 553 | **382** |
| EoMT-L | 3,487 | 1,281 | **1,034** |

Flash is 1.5 to 2.7 times faster than standard attention, but PyTorch's current built-in attention (SDPA,
memory-efficient backend) is faster still. We trained no segmentation model: accuracy was measured with published
EoMT-L weights. See [`application/README.md`](application/README.md) and the result pages in `application/docs/`
(in French; open `index.html` in a browser).

## Run it

The kernel needs an Nvidia GPU, and a CUDA compiler of the same major version as the one PyTorch was built for.
We tested it on a T4 and an A100. Without a GPU, only the CPU tests run and the others are skipped.

```bash
git clone https://github.com/Armanddevacc/FlashAttention.git
cd FlashAttention
pip install torch pytest ninja setuptools

# Build the kernel (GPU only; also downloads the cutlass submodule)
(cd flash-attention-my-version && python3 setup.py build_ext --inplace)

# Test
python3 -m pytest flash-attention-my-version

# Benchmark: figure8 (T4), figure5 and tables (A100), or memory
python3 flash-attention-my-version/bench.py figure8
```

- **Kaggle T4:** run `nvidia_notebook.ipynb`, which does all of the above.
- **Rented A100:** `bash flash-attention-my-version/run_a100.sh` builds, tests and benchmarks.
- **BERT-large:** the steps are at the top of [`run_bert.sh`](flash-attention-my-version/run_bert.sh). It needs 8 A100s.

### Use the attention module

`FlashAttention` and `NaiveAttention` are interchangeable. From `flash-attention-my-version/`, after the build:

```python
import torch
from attn import FlashAttention

q = k = v = torch.randn(2, 12, 1024, 64, device="cuda", dtype=torch.float16)  # (batch, heads, N, 64)
mask = torch.ones(2, 1024, dtype=torch.bool, device="cuda")  # True = keep

out = FlashAttention(dropout_p=0.0)(q, k, v, key_padding_mask=mask)  # same shape as q
```

It supports self-attention in fp16 with head size 64, without a causal mask.

## Repository

| Path | Content |
|---|---|
| [`flash-attention-my-version/`](flash-attention-my-version/) | Kernel, PyTorch modules, tests and benchmarks |
| [`application/`](application/) | Road-scene segmentation with the three attentions |
| [`results/`](results/) | A100 measurements and the published MLPerf results |
| [`poster/`](poster/) | Poster and the script that builds it |
| [`ROADMAP.md`](ROADMAP.md) | Original plan, milestones and the paper's target numbers |

## Credits

- **Kernel:** [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention), under the
  [license in `csrc/`](flash-attention-my-version/csrc/LICENSE).
- **Segmentation model and weights:** [tue-mps/eomt](https://github.com/tue-mps/eomt).
- **Paper:** Dao, Fu, Ermon, Rudra and Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with
  IO-Awareness*, 2022.
