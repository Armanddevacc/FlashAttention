"""Sends sessions to Kaggle from the Mac: python3 application/kaggle/push.py b c

Uploads the current `application/` as a new version of the private code dataset, then pushes the notebook
of each session, which starts it on a T4. `--dry-run` only writes the folders that would be sent.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

APPLICATION = Path(__file__).resolve().parents[1]
USER = "titouanbrunel"
CODE = f"{USER}/flashattention-application-code"
CITYSCAPES = ["chrisviviers/cityscapes-leftimg8bit-trainvaltest",
              "daveleeuestc/cityscapes-leftimg8bit-trainvaltest-labels"]
FRAMES = f"{USER}/cityscapes-demo-stuttgart02"  # private: Cityscapes may not be redistributed
SESSIONS = {  # letter: (notebook, sessions whose output it reads)
    "a": ("session_a_measurements", ""),
    "b": ("session_b_accuracy", ""),  # needs nothing from A: the report is rebuilt on the Mac
    "c": ("session_c_training", ""),
    "d": ("session_d_demo", "ac"),
    "e": ("session_e_budget", ""),
    "f": ("session_f_video", "e"),
}


def kaggle(*args, cwd=None) -> str:
    out = subprocess.run(["kaggle", *args], cwd=cwd, capture_output=True, text=True)
    text = "\n".join(line for line in (out.stdout + out.stderr).splitlines() if "outdated `kaggle`" not in line)
    print(text)
    if out.returncode or "error" in text.lower():
        raise SystemExit(f"kaggle {' '.join(args)} failed")
    return text


def slug(letter: str) -> str:
    return f"{USER}/flashattention-session-{letter}"


def stage_code(folder: Path):
    ignore = shutil.ignore_patterns("__pycache__", "third_party", "results", "*.pyc", ".pytest_cache")
    shutil.copytree(APPLICATION, folder / "application", ignore=ignore)
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": "FlashAttention application code", "id": CODE, "licenses": [{"name": "CC0-1.0"}]}))


def stage_session(folder: Path, letter: str):
    notebook, sources = SESSIONS[letter]
    folder.mkdir()
    shutil.copy(APPLICATION / "kaggle" / f"{notebook}.ipynb", folder)
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": slug(letter), "title": f"flashattention session {letter}", "code_file": f"{notebook}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [CODE, FRAMES] if letter == "f" else [CODE, *CITYSCAPES], "competition_sources": [],
        "kernel_sources": [slug(s) for s in sources],
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sessions", nargs="+", choices=sorted(SESSIONS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(tempfile.mkdtemp(prefix="kaggle-push-"))
    stage_code(root / "code")
    for letter in args.sessions:
        stage_session(root / letter, letter)
    if args.dry_run:
        print(root)
        return

    if not all("COMPLETE" in kaggle("kernels", "status", slug(s))
               for letter in args.sessions for s in SESSIONS[letter][1]):
        raise SystemExit("a session whose output is needed is not complete")
    kaggle("datasets", "version", "-p", ".", "-m", "update", "-r", "zip", cwd=root / "code")
    time.sleep(45)  # the new version has to be processed before a notebook can mount it
    if "ready" not in kaggle("datasets", "status", CODE):
        raise SystemExit("the dataset is not ready yet: run again in a minute")
    for letter in args.sessions:
        kaggle("kernels", "push", "-p", str(root / letter), "--accelerator", "NvidiaTeslaT4")


if __name__ == "__main__":
    main()
