#!/usr/bin/env bash
# Prepares a fresh Kaggle session. Run from anywhere: bash application/kaggle/setup.sh
#   1. EoMT, at the commit we read and tested against
#   2. the Python packages EoMT needs and Kaggle does not have
#   3. our CUDA extension
# torch is never reinstalled: it has to keep the CUDA version of Kaggle's nvcc, or the extension does not build.
set -euo pipefail
cd "$(dirname "$0")/../.."  # repository root

EOMT_DIR=application/third_party/eomt
if [ ! -d "$EOMT_DIR" ]; then
    git clone --quiet https://github.com/tue-mps/eomt.git "$EOMT_DIR"
fi
git -C "$EOMT_DIR" checkout --quiet "$(cat application/EOMT_COMMIT)"

# versions of requirements.txt of EoMT, except torch, torchvision and transformers (Kaggle's own are kept)
pip install --quiet timm==1.0.15 lightning==2.5.1.post0 "jsonargparse[signatures]==4.38" \
    torchmetrics==1.7.1 gitignore_parser==0.1.12

(cd flash-attention-my-version && python3 setup.py build_ext --inplace)

python3 - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
PY
