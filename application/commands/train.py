"""Fine-tune EoMT on Cityscapes with the training code of the EoMT repository.

Only two things are ours: the attention (patched into `EoMT._attn`) and the checkpoint, whose position
embedding is resampled to the 1024 x 1024 crops. Everything else is the EoMT recipe, see the config file.
"""

import json
import sys

from application.attention import BACKENDS, attention_method, label, make_attention
from application.commands.common import add_runtime_arguments
from application.network import export_weights, resample_checkpoint
from application.paths import CONFIG_DIR, EOMT_DIR, REPO_ROOT, RESULTS_DIR, put_on_path
from application.registry import CHECKPOINTS, fetch_weights

TRAIN_IMG_SIZE = (1024, 1024)  # crop size of the Cityscapes recipe
INIT_FROM = {"small": "coco-small", "base": "coco-base"}  # the only sizes with a COCO checkpoint and a config


def add_arguments(parser):
    parser.add_argument("--size", required=True, choices=sorted(INIT_FROM))
    parser.add_argument("--attention", required=True, choices=BACKENDS)
    parser.add_argument("--data", required=True, help="directory holding the two Cityscapes zip files")
    parser.add_argument("--max-epochs", type=int, help="default: the value of the config file")
    parser.add_argument("--auto-epochs", action="store_true",
                        help="number of epochs from the calibration of the same size and attention (8 h budget)")
    parser.add_argument("--max-hours", type=float, help="stop and save after this long, whatever the epoch")
    parser.add_argument("--run-name", help="default: <size>_<attention>")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint of the run")
    add_runtime_arguments(parser)


def run_directory(args):
    return RESULTS_DIR / "runs" / (args.run_name or f"{args.size}_{label(args.attention, args.sdpa_backend)}")


def last_checkpoint(run_dir):
    return run_dir / "log" / "version_0" / "checkpoints" / "last.ckpt"  # Lightning names version 0 "version_0"


def lightning_arguments(args, run_dir, init_weights, extra=()) -> list:
    """The command line of main.py of the EoMT repository. The logger has a fixed name and version, so that
    the checkpoint folder is known and --resume can find it."""
    command = [
        "fit",
        "-c", str(CONFIG_DIR / f"cityscapes_semantic_eomt_{args.size}_1024.yaml"),
        "--data.path", str(args.data),
        "--model.ckpt_path", str(init_weights),
        "--model.load_ckpt_class_head", "False",  # COCO has 133 classes, Cityscapes 19
        "--compile_disabled",  # a custom CUDA extension does not go through torch.compile
        "--trainer.default_root_dir", str(run_dir),
        "--trainer.logger.init_args.save_dir", str(run_dir),
        "--trainer.logger.init_args.name", "log",
        "--trainer.logger.init_args.version", "0",
    ]
    if args.max_epochs:
        command += ["--trainer.max_epochs", str(args.max_epochs)]
    if getattr(args, "max_hours", None):
        minutes = int(args.max_hours * 60)
        command += ["--trainer.max_time", f"00:{minutes // 60:02d}:{minutes % 60:02d}:00"]
    if args.resume:
        command += ["--ckpt_path", str(last_checkpoint(run_dir))]
    return command + list(extra)


def patch_eomt(attention) -> None:
    """Two changes to the EoMT code, both before the command line is parsed:
    - its attention is ours;
    - it logs prediction images to Weights & Biases during validation, which fails with our CSV logger.
    """
    put_on_path(REPO_ROOT)
    put_on_path(EOMT_DIR)
    from models.eomt import EoMT
    from training.lightning_module import LightningModule

    EoMT._attn = attention_method(attention)
    LightningModule.plot_semantic = lambda *args, **kwargs: None


def calibrated_epochs(size: str, attention: str) -> int:
    from application.commands.calibrate import plan_epochs  # calibrate imports this module

    path = RESULTS_DIR / "calibrate" / f"calibrate_{size}_{attention}.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `calibrate --size {size} --attention {attention}` first")
    return plan_epochs(json.loads(path.read_text())["sec_per_step"], budget_hours=8.0, cap=30)


def run(args, extra=(), export=True):
    if getattr(args, "auto_epochs", False):
        args.max_epochs = calibrated_epochs(args.size, args.attention)
        print(f"--max-epochs {args.max_epochs} (from the calibration)")
    run_dir = run_directory(args)
    if run_dir.exists() and not args.resume:
        raise SystemExit(f"{run_dir} exists: pass --resume to continue it, or choose another --run-name")

    key = INIT_FROM[args.size]
    spec = CHECKPOINTS[key]
    init_weights = resample_checkpoint(
        fetch_weights(key), spec.trained_img_size, TRAIN_IMG_SIZE, RESULTS_DIR / "checkpoints" / f"{key}_1024.bin"
    )

    patch_eomt(make_attention(args.attention, args.sdpa_backend))

    import main as eomt_main

    sys.argv = ["main.py", *lightning_arguments(args, run_dir, init_weights, extra)]
    eomt_main.cli_main()

    if export:
        export_weights(last_checkpoint(run_dir), run_dir / "weights.bin")
        print(f"weights of the final epoch: {run_dir / 'weights.bin'}")
