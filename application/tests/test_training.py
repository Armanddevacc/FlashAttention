from types import SimpleNamespace

from application.commands.calibrate import STEPS_PER_EPOCH, plan_epochs
from application.commands.train import last_checkpoint, lightning_arguments


def test_an_epoch_is_185_optimizer_steps():
    assert STEPS_PER_EPOCH == 2975 // 16 == 185


def test_epochs_fill_the_budget_but_never_exceed_the_cap():
    sec_per_step = 3600 / STEPS_PER_EPOCH  # one epoch takes an hour
    assert plan_epochs(sec_per_step, budget_hours=8, cap=30) == 7  # 8 h * 0.9 = 7.2 h
    assert plan_epochs(sec_per_step / 100, budget_hours=8, cap=30) == 30


def test_at_least_one_epoch():
    assert plan_epochs(1000.0, budget_hours=1, cap=30) == 1


def test_command_line_has_a_fixed_checkpoint_location_and_resumes_from_it(tmp_path):
    args = SimpleNamespace(size="small", data="/data", max_epochs=12, resume=True)
    command = lightning_arguments(args, tmp_path, tmp_path / "init.bin")
    assert command[0] == "fit" and "--compile_disabled" in command
    assert command[command.index("--trainer.max_epochs") + 1] == "12"
    assert command[command.index("--ckpt_path") + 1] == str(last_checkpoint(tmp_path))


def test_max_hours_becomes_the_max_time_of_lightning(tmp_path):
    args = SimpleNamespace(size="small", data="/data", max_epochs=None, resume=False, max_hours=9.5)
    command = lightning_arguments(args, tmp_path, tmp_path / "init.bin")
    assert command[command.index("--trainer.max_time") + 1] == "00:09:30:00"
