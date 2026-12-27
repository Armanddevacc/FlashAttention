"""Lightning callbacks used by the training command."""

import json
import time
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback


class StepTimer(Callback):
    """Seconds per optimizer step (one optimizer step = accumulate_grad_batches images) and peak GPU memory.

    The first `skip_steps` steps are not counted: they include the CUDA warm-up.
    """

    def __init__(self, out_path: str, skip_steps: int = 5):
        self.out_path = Path(out_path)
        self.skip_steps = skip_steps
        self.stamps = []  # (global_step, time) at the end of each optimizer step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.stamps or trainer.global_step != self.stamps[-1][0]:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.stamps.append((trainer.global_step, time.perf_counter()))

    def on_train_end(self, trainer, pl_module):
        counted = self.stamps[self.skip_steps :]
        steps = counted[-1][0] - counted[0][0]
        seconds = counted[-1][1] - counted[0][1]
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_text(
            json.dumps(
                {
                    "sec_per_step": seconds / steps,
                    "steps_counted": steps,
                    "accumulate_grad_batches": trainer.accumulate_grad_batches,
                    "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
                },
                indent=2,
            )
        )
