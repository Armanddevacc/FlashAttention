import csv

import bench
import torch


def fake_result(rounds, launch=0.1):
    return {
        "times": rounds,
        "launch": [launch] * len(rounds),
        "clock": [1000.0] * len(rounds),
        "temperature": [50.0] * len(rounds),
    }


def test_speedup_is_computed_round_by_round():
    # The GPU is twice as slow in the last round: the speedup must not see it.
    results = {
        "naive": fake_result([4.0, 4.0, 8.0]),
        "flash": fake_result([2.0, 2.0, 4.0]),
    }
    naive, flash = bench.summarize(results, paper=2.5)
    assert "speedup" not in naive
    assert flash["speedup"] == flash["speedup_min"] == flash["speedup_max"] == 2.0
    assert flash["paper"] == 2.5


def test_only_flash_is_compared_with_the_paper():
    results = {
        "naive": fake_result([6.0, 6.0]),
        "naive_matmul": fake_result([4.0, 4.0]),
        "flash": fake_result([2.0, 2.0]),
    }
    naive, matmul, flash = bench.summarize(results, paper=2.5)
    assert matmul["speedup"] == 1.5 and "paper" not in matmul
    assert flash["speedup"] == 3.0 and flash["paper"] == 2.5
    assert flash["speedup_over_matmul"] == 2.0
    for row in (naive, matmul, flash):
        bench.print_row({"setting": "", "pass": "", "N": 1, **row})


def test_cpu_bound_rows_are_marked():
    results = {
        "naive": fake_result([1.9, 1.9], launch=1.8),
        "flash": fake_result([1.9, 1.9], launch=0.2),
    }
    naive, flash = bench.summarize(results, paper=None)
    assert naive["cpu_bound"] and not flash["cpu_bound"]


def test_the_gpu_is_not_drained_between_calls(monkeypatch):
    events = []
    monkeypatch.setattr(bench, "synchronize", lambda: events.append("sync"))
    bench.time_block(lambda: events.append("call"), reps=3)
    assert events == ["sync", "call", "call", "call", "sync"]


def test_measure_alternates_the_variants():
    calls = []
    fns = {name: lambda name=name: calls.append(name) for name in ("a", "b")}
    results = bench.measure(fns, rounds=2, reps=1, warmup=0)
    order = [name for i, name in enumerate(calls) if i == 0 or calls[i - 1] != name]
    assert order == ["a", "b", "a"]  # a b, then b a
    assert [len(r["times"]) for r in results.values()] == [2, 2]


def test_out_of_memory_keeps_the_other_variants():
    def fail():
        raise torch.cuda.OutOfMemoryError

    results = bench.measure({"naive": fail, "flash": lambda: None}, rounds=2, reps=2)
    naive, flash = bench.summarize(results, paper=None)
    assert naive == {"variant": "naive", "out_of_memory": True}
    assert "speedup" not in flash and flash["median_ms"] >= 0
    for row in (naive, flash):
        bench.print_row({"setting": "", "pass": "", "N": 1, **row})


def test_speed_on_cpu(tmp_path):
    rows = bench.run_speed(
        ["naive", "naive_matmul"],
        [32],
        batch=2,
        heads=2,
        dtype=torch.float32,
        device="cpu",
        rounds=2,
        reps=2,
        warmup=1,
        paper_speedups={("mask only", "forward"): {32: 2.0}},
        paper_times={("mask only", "forward", "naive"): {32: 5.0}},
    )
    assert len(rows) == 2 * len(bench.SETTINGS) * len(bench.PASSES)
    compared = [(r["setting"], r["pass"]) for r in rows if "paper_ms" in r]
    assert compared == [("mask only", "forward")]

    path = tmp_path / "results" / "figure8.csv"
    bench.write_csv(rows, path, {"gpu": "none"})
    with open(path) as f:
        written = list(csv.DictReader(f))
    assert len(written) == len(rows)
    assert written[0]["gpu"] == "none" and float(written[0]["median_ms"]) > 0


def test_paper_numbers_are_complete():
    for experiment in bench.EXPERIMENTS.values():
        for numbers in (
            *experiment["speedups"].values(),
            *experiment["times"].values(),
        ):
            assert tuple(numbers) == experiment["seq_lens"]
    # Tables 18 and 20 at N = 1024: 1.27 / 0.68 and 3.67 / 2.29
    speedups = bench.EXPERIMENTS["tables"]["speedups"]
    assert round(speedups["no mask, no dropout", "forward"][1024], 2) == 1.87
    assert round(speedups["no mask, no dropout", "forward + backward"][1024], 2) == 1.60
