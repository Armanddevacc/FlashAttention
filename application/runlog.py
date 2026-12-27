"""Seeds, environment description and result files. One JSON file per measurement, never overwritten."""

import json
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from application.paths import EOMT_COMMIT, REPO_ROOT, RESULTS_DIR

SEED = 0  # same as seed_everything_default of the EoMT command line


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _version(package: str) -> str:
    try:
        return __import__(package).__version__
    except ImportError:
        return "not installed"


def environment() -> dict:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    try:
        commit = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": gpu,
        "compute_capability": list(torch.cuda.get_device_capability(0)) if gpu else None,
        "timm": _version("timm"),
        "lightning": _version("lightning"),
        "repo_commit": commit,
        "eomt_commit": EOMT_COMMIT,
        "seed": SEED,
    }


def result_path(phase: str, key: str) -> Path:
    return RESULTS_DIR / phase / f"{key}.json"


def write_result(phase: str, key: str, payload: dict) -> Path:
    path = result_path(phase, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"phase": phase, **payload, "environment": environment()}, indent=2))
    return path


def read_results(phase: str) -> list:
    return [json.loads(p.read_text()) for p in sorted((RESULTS_DIR / phase).glob("*.json"))]
