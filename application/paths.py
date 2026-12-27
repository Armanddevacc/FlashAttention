"""Where things live. Every other module takes its paths from here."""

import os
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
KERNEL_DIR = REPO_ROOT / "flash-attention-my-version"
CONFIG_DIR = PACKAGE_DIR / "configs"
EOMT_DIR = Path(os.environ.get("EOMT_DIR", PACKAGE_DIR / "third_party" / "eomt"))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", PACKAGE_DIR / "results"))
EOMT_COMMIT = (PACKAGE_DIR / "EOMT_COMMIT").read_text().strip()


def put_on_path(directory: Path) -> None:
    """Make `directory` importable. It goes first: EoMT's `datasets` must win over Hugging Face's."""
    path = str(directory)
    if path not in sys.path:
        sys.path.insert(0, path)
