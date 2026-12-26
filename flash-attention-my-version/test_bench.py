import csv

import bench
import torch


def fake_result(rounds):
    return {
        "times": rounds,
        "clock": [1000.0] * len(rounds),
        "temperature": [50.0] * len(rounds),
    }


def test_speedup_is_computed_round_by_round():
    # The GPU is twice as slow in the last round: the speedup must not see it.
    results = {
        "naive": fake_result([[4.0, 4.0], [4.0, 4.0], [8.0, 8.0]]),
        "flash": fake_result([[2.0, 2.0], [2.0, 2.0], [4.0, 4.0]]),
    }
    naive, flash = bench.summarize(results, paper=2.5)
    assert "speedup" not in naive
    assert flash["speedup"] == flash["speedup_min"] == flash["speedup_max"] == 2.0
    assert flash["paper"] == 2.5


def test_their_kernel_is_compared_with_their_naive():
    results = {
        "naive": fake_result([[4.0, 4.0]]),
        "authors-naive": fake_result([[8.0, 8.0]]),
        "authors-flash": fake_result([[2.0, 2.0]]),
    }
    _, naive, flash = bench.summarize(results, paper=2.5)
    assert (naive["baseline"], naive["speedup"], naive["paper"]) == ("naive", 0.5, None)
    assert (flash["baseline"], flash["speedup"]) == ("authors-naive", 4.0)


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


def test_figure8_on_cpu(tmp_path):
    rows = bench.run_figure8(
        ["naive", "authors-naive"],
        [32],
        batch=2,
        heads=2,
        dtype=torch.float32,
        device="cpu",
        rounds=2,
        reps=2,
        warmup=1,
    )
    assert len(rows) == 2 * len(bench.SETTINGS) * len(bench.PASSES)

    path = tmp_path / "results" / "figure8.csv"
    bench.write_csv(rows, path, {"gpu": "none"})
    with open(path) as f:
        written = list(csv.DictReader(f))
    assert len(written) == len(rows)
    assert written[0]["gpu"] == "none" and float(written[0]["median_ms"]) > 0
