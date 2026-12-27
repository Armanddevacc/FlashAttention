"""How many epochs fit in the time we have? Measures 60 optimizer steps, then applies one formula."""

import json
import shutil

from application.commands import train
from application.paths import RESULTS_DIR

TRAIN_IMAGES = 2975  # Cityscapes train
EFFECTIVE_BATCH = 16  # batch 1 x accumulate_grad_batches 16, as in configs/*.yaml
STEPS_PER_EPOCH = TRAIN_IMAGES // EFFECTIVE_BATCH  # drop_last, as in the EoMT data module
CALIBRATION_STEPS = 60


def plan_epochs(sec_per_step: float, budget_hours: float, cap: int, margin: float = 0.1) -> int:
    """Largest number of epochs, at most `cap`, whose training fits in `budget_hours` once `margin` of the
    budget is kept for the validations (every 5 epochs) and restarts. At least 1."""
    seconds_per_epoch = sec_per_step * STEPS_PER_EPOCH
    return max(1, min(cap, int(budget_hours * 3600 * (1 - margin) // seconds_per_epoch)))


def add_arguments(parser):
    train.add_arguments(parser)
    parser.add_argument("--budget-hours", type=float, default=8.0,
                        help="GPU hours for the training: one Kaggle session is at most 12 h")
    parser.add_argument("--cap", type=int, default=30,
                        help="never more epochs than this (the config file default)")


def run(args):
    args.run_name = f"calibrate_{args.size}_{args.attention}"
    shutil.rmtree(train.run_directory(args), ignore_errors=True)  # a calibration is disposable
    out = RESULTS_DIR / "calibrate" / f"{args.run_name}.json"
    extra = [
        f"--trainer.max_steps={CALIBRATION_STEPS}",
        "--trainer.limit_val_batches=0",
        "--trainer.num_sanity_val_steps=0",
        "--trainer.callbacks+=application.callbacks.StepTimer",
        f"--trainer.callbacks.out_path={out}",
    ]
    train.run(args, extra, export=False)
    measured = json.loads(out.read_text())
    epochs = plan_epochs(measured["sec_per_step"], args.budget_hours, args.cap)
    print(f"{measured['sec_per_step']:.1f} s per optimizer step, peak memory {measured['peak_memory_mib']:.0f} MiB")
    print(f"{STEPS_PER_EPOCH} steps per epoch -> {measured['sec_per_step'] * STEPS_PER_EPOCH / 60:.1f} min per epoch")
    print(f"budget {args.budget_hours} h -> --max-epochs {epochs}")
