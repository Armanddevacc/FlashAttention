# application: road-sign segmentation with three attentions

**Results: open [`docs/index.html`](docs/index.html) in a browser** (goal, what is measured, what is missing).
`python application/docs/build.py` rebuilds the pages and figures from `docs/data/`.

**Main result (session E):** at about 300 ms per image on a T4, naive affords 1024x512 and flash 1280x640, which gives +3.5
IoU points on the five small classes (EoMT-L, 500 images). See `docs/budget.html`.

Question: under a latency budget, does the fused attention let a ViT segmenter run at a higher resolution, and does
that higher resolution give more detail (IoU on thin classes such as poles and traffic signs)?
FlashAttention computes the same output as naive attention. The gain is speed and memory, not a better model.

Model: EoMT (ViT encoder with queries, `tue-mps/eomt`, pinned in `EOMT_COMMIT`), run in fp16 without masked attention.
Attentions compared: `naive` (`NaiveAttention` of `../flash-attention-my-version`), `sdpa` (PyTorch, backend forced, reported as "SDPA"), `flash`
(the CUDA kernel in `../flash-attention-my-version`, which this folder does not modify).

**In all current results, `flash` is the authors' kernel of 4 June 2022**, not ours.

## What we did, and what is not ours

We did:
- plug the three attentions into EoMT;
- on a Tesla T4: latency, memory and attention share (sizes S, B, L, four resolutions), long sequences, accuracy against fp32;
- IoU per resolution with an EoMT-L already trained on Cityscapes;
- cost of one training step of EoMT-S, for each attention;
- check why naive attention is slower at some sequence lengths.

Not ours: the CUDA kernel (FlashAttention authors), the naive attention and the Python wrapper of the kernel
(`../flash-attention-my-version`), the EoMT model and its Cityscapes weights (`tue-mps/eomt`).

Not done: no model is trained, and the demo has not been run.

## Layout

| Path | Role |
|---|---|
| `attention.py` | the three attentions, and `plug_attention` which replaces `EoMT._attn` |
| `network.py` | build the EoMT, load weights (resampling `pos_embed`), `segment` |
| `registry.py` | checkpoints and architectures (num queries, blocks) |
| `cityscapes.py`, `metrics.py` | validation set read from the zips, IoU |
| `runlog.py` | one JSON per measurement in `results/<phase>/`; existing results are skipped unless `--force` |
| `commands/` | one module per command |
| `configs/` | Lightning configs for fine-tuning small and base |
| `docs/` | result pages (French), their figures, raw measurements, `build.py` |
| `kaggle/` | `setup.sh` and the four session notebooks (`make_notebooks.py` regenerates them) |
| `tests/` | `python -m pytest application/tests` from the repo root (some need timm and the EoMT clone) |

## Commands (run from the repository root)

| Phase | Command | Output |
|---|---|---|
| 0 | `python -m application smoke --data DIR` | PASS / FAIL lines |
| 1 | `latency` | latency, peak memory, attention share per size x resolution x attention |
| 2 | `evaluate --data DIR --model cityscapes-large --attention sdpa` | IoU per class per resolution |
| 3 | `equivalence` | error against fp32 for N = 1 024 to 12 800 |
| B | `temporal` | T frames of 640 x 640 as one sequence (random weights, systems benchmark only) |
| 4 | `prepare_data` if Cityscapes is extracted, `calibrate`, then `train --size small --attention sdpa --auto-epochs --data DIR` | fine-tuned weights |
| E | `predictions --data DIR --resolutions ...` | segmentations of 20 validation images per attention and size |
| F | `demo --video FILE_OR_FOLDER --model cityscapes-large --budget-ms 305` | comparison mp4, sizes picked from the latency results |
| 6 | `report` | tables and plots in `results/report/` |

`DIR` holds `leftImg8bit_trainvaltest.zip` and `gtFine_trainvaltest.zip`, read without unzipping.

## Decisions of sessions A to D (initial plan)

Sessions E and F differ: eleven 2:1 sizes from 768x384 to 1536x768, a headline budget of about 300 ms (at 100 ms both
attentions afford the same size), EoMT-L only, no training.

- **Resolutions** (width x height): 1024x512, 1536x768, 2048x1024, 2560x1280. N = (H/16)(W/16) + 5 prefix tokens, from 2 053 to 12 805.
- **Budget**: 100 ms on a T4 (roadmap). 33 ms is reported as well. The demo picks, per attention, the largest resolution within the budget from the latency results.
- **Precision**: fp16 everywhere. The T4 has no bf16 and the kernel is fp16-only.
- **Checkpoints**: Cityscapes has only an EoMT-L checkpoint, used for the accuracy curve. EoMT-S and B are fine-tuned by us from the COCO checkpoints (1024 x 1024 crops). Latency and plan B use random weights and pixels (speed does not depend on them).
- **Whole-image inference** at each resolution, with `pos_embed` resampled (bicubic). The official protocol (two 1024 x 1024 windows) is not used because it hides the resolution effect.
- **SDPA** is forced to the memory-efficient backend, the only fused one on a T4, and labelled `sdpa-efficient`.
- **Training length**: `calibrate` measures s/step for 60 steps and prints `--max-epochs` for an 8 h budget (10 % margin, cap 30). Seed 0 everywhere.
- **Plan B** is dropped first if time runs short.
- **Kaggle** receives this folder as a private dataset, and clones the repository for the kernel, at the commit in `KERNEL_COMMIT`.

## Open

See `docs/a_faire.html`. In short:

- Every `flash` result is the authors' kernel.
- Naive latency depends on the sequence length: slower when it is not a multiple of 8, as in the network (`kaggle/check_naive_size/`).
- No model is trained. The session C notebook still trains with SDPA: the attention has to be chosen first.
- Do not train with the authors' June 2022 backward without the dQ race fix (`ea38d3d2`).
- The comparison video (session F) is computed offline and replayed at camera speed; it is not a real-time demo.
- `python application/docs/budget_page.py RESULTS OUT` builds the page with the budget slider from the output of session E.

## Kaggle, step by step

1. Upload `application/` as a private dataset (keep the folder name `application`, so `application/__main__.py` exists in it).
2. Upload the two Cityscapes zips as a private dataset (session F reads instead a private dataset with the frames of one Cityscapes demo sequence).
3. New notebook from `kaggle/session_*.ipynb`: accelerator GPU T4 x2, Internet on, add the datasets. Run all.
4. Save the version ("Save & Run All"): `results/` is in the notebook output. Add that output as input of the next session; the setup cell copies it back.
5. Sessions: A (measurements, 5-6 h), B (accuracy, 3-4 h), C (training, ~9 h), D (accuracy of the fine-tuned model and demo, ~2 h). C builds the zips, calibrates, takes the number of epochs from the calibration and trains with SDPA.
6. If a session is cut during training, rerun the training cell with `--resume`.

## What is verified, and what is not

Verified on a CPU: the unit tests (27 pass with the EoMT clone, on the repository as of commit `824a8c9`).
Verified on a T4 (commit `d66f8e1`, authors' kernel): `smoke`, `latency`, `equivalence`, `temporal`, `evaluate`, `calibrate`.

Not verified: a full training run, `--resume`, and `demo`.
