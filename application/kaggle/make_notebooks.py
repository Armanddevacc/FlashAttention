"""Writes the four Kaggle notebooks next to this file: python application/kaggle/make_notebooks.py

Each notebook is one session (at most 12 h). They share a setup; each session restores the results of the
previous ones, which Kaggle exposes as inputs once their notebook has been saved ("Save & Run All").
"""

import json
from pathlib import Path

SETUP = [
    ("markdown", "Needs: GPU T4 (one of the two is used), Internet on, the datasets listed in application/README.md."),
    ("code", 'import os\nos.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Kaggle may give two T4: all measurements use one'),
    ("code", """%%bash
set -euo pipefail
cd /kaggle/working
[ -d FlashAttention ] || git clone --quiet https://github.com/Armanddevacc/FlashAttention.git
# our code comes from a Kaggle dataset: the folder that holds EOMT_COMMIT, however it is mounted
marker=$(find /kaggle/input -type f -name EOMT_COMMIT -not -path '*/FlashAttention/*' | head -n 1)
[ -n "$marker" ] || { echo "our code is not in /kaggle/input"; exit 1; }
source=$(dirname "$marker")
# the kernel repository, frozen at one commit
git -C FlashAttention checkout --quiet "$(cat "$source/KERNEL_COMMIT")"
git -C FlashAttention log -1 --format='kernel commit %H'
rm -rf FlashAttention/application && cp -r "$source" FlashAttention/application
bash FlashAttention/application/kaggle/setup.sh
# results of the previous sessions
mkdir -p FlashAttention/application/results
for dir in $(find /kaggle/input -type d -path '*application/results'); do cp -rn "$dir"/. FlashAttention/application/results/; done"""),
    ("code", """import subprocess
REPO = "/kaggle/working/FlashAttention"
DATA = "/kaggle/input"  # searched for the Cityscapes zips, or for the folders leftImg8bit/val and gtFine/val
def app(command, required=False):
    get_ipython().system(f"cd {REPO} && python -m application {command}")
    if required and get_ipython().user_ns["_exit_code"] != 0:
        raise RuntimeError(f"'{command}' failed: the session stops here")"""),
]

SESSIONS = {
    "session_a_measurements": ("Session A: speed, memory, accuracy of the kernel. About 5 to 6 GPU hours.", [
        ("markdown", "Phase 0. Stops at the first problem."),
        ("code", "app(f'smoke --data {DATA}', required=True)"),
        ("markdown", "Phase 1. Whole network, batch 1, small / base / large, four resolutions, three attentions."),
        ("code", "app('latency')"),
        ("markdown", "Phase 3. Is each fused attention as accurate as naive fp16 at 1 024 to 12 800 tokens?"),
        ("code", "app('equivalence')"),
        ("markdown", "Plan B. T frames as one sequence."),
        ("code", "app('temporal')"),
        ("code", "app('report')"),
    ]),
    "session_b_accuracy": ("Session B: IoU against resolution with the Cityscapes checkpoint. About 3 to 4 GPU hours.", [
        ("markdown", "The curve: SDPA, all 500 validation images, four resolutions. Same outputs as naive, but SDPA does not run out of memory."),
        ("code", "app(f'evaluate --data {DATA} --model cityscapes-large --attention sdpa')"),
        ("markdown", "Naive and flash on the first 50 images: identical IoU expected, and where naive runs out of memory."),
        ("code", "app(f'evaluate --data {DATA} --model cityscapes-large --attention naive --limit 50')"),
        ("code", "app(f'evaluate --data {DATA} --model cityscapes-large --attention flash --limit 50')"),
        ("code", "app('report')"),
    ]),
    "session_c_training": ("Session C: fine-tune EoMT-S on Cityscapes, with SDPA. At most 11 GPU hours.", [
        ("markdown", "The training code of EoMT reads two zips: they are built from the folders, outside the saved output."),
        ("code", "TRAIN = '/tmp/cityscapes'\napp(f'prepare_data --data {DATA} --output {TRAIN}', required=True)"),
        ("markdown", "60 optimizer steps each: speed, memory and first losses (same seed, same data order)."),
        ("code", "for attention in ('naive', 'sdpa', 'flash'):\n"
                 "    app(f'calibrate --size small --attention {attention} --data {TRAIN}', required=attention == 'sdpa')"),
        ("markdown", "Training with SDPA: the backward of the flash kernel has a known race condition. "
                     "The number of epochs comes from the calibration; after 9 h 30 it stops and saves. "
                     "If the session is cut, run the same cell again with --resume added."),
        ("code", "app(f'train --size small --attention sdpa --data {TRAIN} --auto-epochs --max-hours 9.5', required=True)"),
        ("code", "app('report')"),
    ]),
    "session_d_demo": ("Session D: accuracy of the fine-tuned model, then the video. About 2 GPU hours.", [
        ("markdown", "Needs the output of session C as input (weights in results/runs/small_sdpa-efficient/weights.bin) and a video in a Kaggle dataset."),
        ("code", "WEIGHTS = f'{REPO}/application/results/runs/small_sdpa-efficient/weights.bin'\n"
                 "app(f'evaluate --data {DATA} --model cityscapes-small --weights {WEIGHTS} --attention sdpa')"),
        ("code", "VIDEO = subprocess.check_output(\"find /kaggle/input -name '*.mp4' | head -n 1\", shell=True, text=True).strip()\n"
                 "app(f'demo --video {VIDEO} --model cityscapes-small --weights {WEIGHTS} --output /kaggle/working/demo.mp4')"),
        ("code", "app('report')"),
    ]),
    "session_e_budget": ("Session E: under a time budget, naive against flash (authors' code) with EoMT-L. About 1 to 2 GPU hours.", [
        ("code", "SIZES = ' '.join(f'{w}x{w // 2}' for w in (768, 896, 1024, 1088, 1152, 1216, 1280, 1344, 1408, 1472, 1536))"),
        ("markdown", "Time per image of the whole network at each size."),
        ("code", "app(f'latency --sizes large --attentions naive flash --resolutions {SIZES}', required=True)"),
        ("markdown", "IoU on the 500 validation images, at each size, with flash (naive computes the same output)."),
        ("code", "app(f'evaluate --data {DATA} --model cityscapes-large --attention flash --resolutions {SIZES}', required=True)"),
        ("markdown", "Check of that statement: naive and flash on the same 50 images."),
        ("code", "for attention in ('naive', 'flash'):\n"
                 "    app(f'evaluate --data {DATA} --model cityscapes-large --attention {attention} --limit 50 --resolutions 1152x576 1536x768')"),
        ("markdown", "Segmentations of 20 images (one out of 25), by both attentions at every size."),
        ("code", "app(f'predictions --data {DATA} --resolutions {SIZES}', required=True)"),
    ]),
    "session_f_video": ("Session F: comparison video at 305 ms per image, naive against flash. Under 1 GPU hour.", [
        ("markdown", "Needs the output of session E (measured latencies) and the frames of one Cityscapes demo sequence."),
        ("code", "FRAMES = subprocess.check_output(\"find /kaggle/input -name 'stuttgart_02*.jpg' | head -n 1\", shell=True, text=True).strip().rsplit('/', 1)[0]\n"
                 "app(f'demo --video {FRAMES} --model cityscapes-large --budget-ms 305 --output /kaggle/working/raw.mp4', required=True)"),
        ("code", "!ffmpeg -y -loglevel error -i /kaggle/working/raw.mp4 -c:v libx264 -crf 20 -pix_fmt yuv420p /kaggle/working/comparison.mp4 && rm /kaggle/working/raw.mp4\n"
                 "!rm -rf /kaggle/working/FlashAttention\n!ls -lh /kaggle/working"),
    ]),
}


def notebook(title, cells):
    def cell(kind, source):
        base = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
        return {**base, "outputs": [], "execution_count": None} if kind == "code" else base

    return {
        "cells": [cell("markdown", f"# {title}")] + [cell(kind, source) for kind, source in cells],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    here = Path(__file__).parent
    for name, (title, cells) in SESSIONS.items():
        (here / f"{name}.ipynb").write_text(json.dumps(notebook(title, SETUP + cells), indent=1))
        print(here / f"{name}.ipynb")
