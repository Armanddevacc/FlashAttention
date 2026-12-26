import json

import pytest
from bert_results import compare, parse_log, read_runs


def make_log(minutes, samples, status="success", evals=3):
    def line(key, seconds, value=None, **metadata):
        event = {
            "time_ms": int(seconds * 1000),
            "key": key,
            "value": value,
            "metadata": metadata,
        }
        return ":::MLLOG " + json.dumps(event)

    lines = ["some other output", line("run_start", 0)]
    # the first evaluation comes late, because of the start-up
    lines += [line("eval_accuracy", 100 + 60 * i, 0.70 + i / 100) for i in range(evals)]
    lines += [line("train_samples", minutes * 60, samples)]
    lines += [line("run_stop", minutes * 60, status=status)]
    return "\n".join(lines)


def test_parse_log():
    run = parse_log(make_log(minutes=10, samples=1_500_000))
    assert run["reached"]
    assert run["minutes"] == 10
    assert run["seq_per_s"] == 2500
    assert run["eval_seq_per_s"] == 2500  # 150,000 samples in 60 s, start-up excluded
    assert run["accuracy"] == 0.72


def test_events_logged_twice_count_once():
    log = make_log(minutes=10, samples=1_500_000)
    assert parse_log(log + "\n" + log) == parse_log(log)


def test_crashed_run_and_broken_line():
    assert (
        parse_log(':::MLLOG {"key": "run_start", "time_ms": 0}\n:::MLLOG {"key": "ru')
        is None
    )


def test_compare_splits_speed_and_samples(tmp_path):
    (tmp_path / "train_nvidia_accum1_seed1.log").write_text(make_log(20, 2_800_000))
    (tmp_path / "train_flash_accum1_seed1.log").write_text(make_log(16, 2_400_000))
    # neither of these may change the result
    (tmp_path / "train_flash_accum1_seed2.log").write_text(
        make_log(30, 4_500_000, "aborted")
    )
    (tmp_path / "train_flash_accum2_seed1.log").write_text(make_log(40, 2_400_000))
    (tmp_path / "train_flash_accum1_seed3.log").write_text("crash")
    runs, unfinished = read_runs(tmp_path)
    assert unfinished == ["train_flash_accum1_seed3.log"]
    ratio = next(line for line in compare(runs) if "flash / nvidia" in line)
    numbers = [
        float(word[:-1])
        for word in ratio.split()
        if word[0].isdigit() and word.endswith("x")
    ]
    speed, samples, time = numbers
    assert time == 1.25
    assert speed * samples == pytest.approx(time, rel=1e-3)


def test_memory(tmp_path):
    (tmp_path / "speed_flash_accum1_seed1.log").write_text(
        make_log(5, 600_000, "aborted")
    )
    rows = [
        "timestamp, index, temperature.gpu, clocks.current.sm [MHz], memory.used [MiB], memory.total [MiB]"
    ]
    rows += ["2026/12/27 10:00:00.000, 0, 50, 1410, 31000, 40960"]
    rows += ["2026/12/27 10:00:00.000, 1, 50, 1410, 32000, 40960"]
    (tmp_path / "speed_flash_accum1_seed1.gpu.csv").write_text("\n".join(rows))
    assert read_runs(tmp_path)[0][0]["peak_memory_mb"] == 32000
