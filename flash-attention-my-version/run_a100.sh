#!/usr/bin/env bash
# Milestone A5, on a rented A100: build, test, benchmark. From a fresh clone:
#
#     bash flash-attention-my-version/run_a100.sh
#
# Options go to the speed benchmarks. For a quick rehearsal on a T4: --seq-lens 128 1024
# Results: results/ and results-a100.tar.gz. Copy that file before deleting the machine.
set -euo pipefail
cd "$(dirname "$0")/.."
CODE=flash-attention-my-version
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID
export PIP_BREAK_SYSTEM_PACKAGES=1 # the machine is disposable
mkdir -p results
exec > >(tee results/a100_log.txt) 2>&1

echo "== Machine"
nvidia-smi
nvcc --version
python3 -c "import torch; print('PyTorch', torch.__version__, 'built for CUDA', torch.version.cuda)"
# another program on the GPU would spoil the timings
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv

echo "== Build"
python3 -m pip install -q pytest ninja setuptools uv
(cd $CODE && python3 setup.py build_ext --inplace > ../results/build_log.txt 2>&1) ||
    { tail -40 results/build_log.txt; exit 1; }

echo "== Tests (the timings mean nothing if they fail)"
python3 -m pytest $CODE -q --color=no

echo "== Benchmarks"
python3 $CODE/bench.py figure5 "$@"
python3 $CODE/bench.py tables "$@"
python3 $CODE/bench.py memory
tar czf results-a100.tar.gz results # already safe if the next step fails

echo "== Naive with PyTorch 1.12.1 (2022), to compare with the paper's times"
python3 -m uv venv --clear --python 3.10 .venv-2022
python3 -m uv pip install -q --python .venv-2022/bin/python "numpy<2" \
    "torch==1.12.1+cu116" --extra-index-url https://download.pytorch.org/whl/cu116 \
    --index-strategy unsafe-best-match
.venv-2022/bin/python $CODE/bench.py tables --variants naive naive_matmul --out results/tables_naive_torch-1.12.1.csv "$@"

echo "== Done: copy $PWD/results-a100.tar.gz to your computer, then terminate the machine"
sleep 1 # let tee finish writing the log
tar czf results-a100.tar.gz results
