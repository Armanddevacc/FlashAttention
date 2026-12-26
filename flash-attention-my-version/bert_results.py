"""
Milestone A6: summarise the BERT-large logs written by run_bert.sh.

    python3 bert_results.py ../results/bert

Also compares them with the runs published by MLPerf (published_mlperf.csv in the same folder), which
come from other machines. Works on the logs published by MLPerf too. Standard library only (runs in the 2021 image).

Time to 72.0% = samples needed / samples per second. Only the second factor measures how fast the
code is; the first depends on the seed and the learning rate. So we report both.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

EVAL_EVERY = 150_000  # samples between two evaluations, in both configurations
FIELDS = [
    "file",
    "kind",
    "version",
    "accum",
    "reached",
    "minutes",
    "samples",
    "seq_per_s",
]
FIELDS += ["eval_seq_per_s", "accuracy", "peak_memory_mb"]


def parse_log(text):
    """One run, or None if it did not finish."""
    events = {}
    for line in text.splitlines():
        start = line.find(":::MLLOG ")
        if start < 0:
            continue
        try:
            event = json.loads(line[start + len(":::MLLOG ") :])
        except json.JSONDecodeError:  # two processes wrote on the same line
            continue
        events.setdefault(event["key"], []).append(event)
    if "run_start" not in events or "run_stop" not in events:
        return None
    start, stop = events["run_start"][0], events["run_stop"][-1]
    seconds = (stop["time_ms"] - start["time_ms"]) / 1000
    samples = events["train_samples"][-1]["value"]
    # a set, in case the same events were logged twice
    evals = sorted(
        {(e["time_ms"], e["value"]) for e in events.get("eval_accuracy", [])}
    )
    run = {
        "reached": stop["metadata"].get("status") == "success",
        "minutes": round(seconds / 60, 2),
        "samples": samples,
        "seq_per_s": round(samples / seconds),
        "eval_seq_per_s": "",
        "accuracy": round(evals[-1][1], 4) if evals else "",
    }
    if len(evals) > 1:  # without the start-up: the fair number for short runs
        between = (evals[-1][0] - evals[0][0]) / 1000
        run["eval_seq_per_s"] = round((len(evals) - 1) * EVAL_EVERY / between)
    return run


def peak_memory(path):
    """Highest memory use of any GPU, from the nvidia-smi file next to the log."""
    if not path.exists():
        return ""
    used = [row[4].strip() for row in csv.reader(path.open()) if len(row) == 6]
    return max((int(x) for x in used if x.isdigit()), default="")


def read_runs(folder):
    runs, unfinished = [], []
    for path in sorted(folder.glob("*_*_accum*_seed*.log")):
        run = parse_log(path.read_text(errors="replace"))
        if run is None:
            unfinished.append(path.name)
            continue
        kind, version, accum, _ = path.stem.split("_")
        run.update(
            file=path.name, kind=kind, version=version, accum=accum[len("accum") :]
        )
        if kind == "speed":  # its target is not 72.0%, see run_bert.sh
            run["reached"] = ""
        run["peak_memory_mb"] = peak_memory(path.with_suffix(".gpu.csv"))
        runs.append(run)
    return runs, unfinished


def spread(values):
    mean = statistics.mean(values)
    return (
        f"{mean:.4g} ± {statistics.stdev(values):.2g}"
        if len(values) > 1
        else f"{mean:.4g}"
    )


def read_published(path):
    """The runs published by MLPerf, in the same format as read_runs."""
    with path.open(newline="") as f:
        return [
            {
                **row,
                "reached": row["reached"] == "True",
                "minutes": float(row["minutes"]),
                "samples": int(row["samples"]),
                "seq_per_s": int(row["seq_per_s"]),
                "eval_seq_per_s": int(row["eval_seq_per_s"]),
            }
            for row in csv.DictReader(f)
        ]


def summarize(kind, name, runs):
    """(means, lines of text) for one version. The means are None if no run is usable."""
    lines = []
    if kind == "train":  # a run that never reaches the target has no time to 72.0%
        missed = sum(not r["reached"] for r in runs)
        runs = [r for r in runs if r["reached"]]
        if missed:
            lines.append(
                f"  {name}: {missed} run(s) did not reach the target, left out"
            )
    speed = "seq_per_s" if kind == "train" else "eval_seq_per_s"
    speeds = [r[speed] for r in runs if r[speed] != ""]
    if not speeds:
        return None, lines
    means = {"speed": statistics.mean(speeds)}
    text = f"  {name}: {len(runs)} run(s), {spread(speeds)} seq/s"
    if kind == "train":
        minutes = [r["minutes"] for r in runs]
        samples = [r["samples"] / 1e6 for r in runs]
        means["minutes"] = statistics.mean(minutes)
        means["samples"] = statistics.mean(samples)
        text += f", {spread(minutes)} min, {spread(samples)}M samples"
    return means, [*lines, text]


def ratio(kind, name, flash, other):
    text = f"  flash / {name}: {flash['speed'] / other['speed']:.3f}x in seq/s"
    if kind == "train":
        text += (
            f", {other['samples'] / flash['samples']:.3f}x from needing fewer samples"
        )
        text += f", {other['minutes'] / flash['minutes']:.3f}x in time to 72.0%"
    return text


def compare(runs, published=()):
    """
    Lines of text: each version, then flash against the others. Never mixes kinds or accum.
    The published runs are full runs with accum 1, on other machines. For short runs, only their
    speed is used.
    """
    lines = []
    for kind, accum in sorted({(r["kind"], r["accum"]) for r in runs}):
        lines.append(f"{kind}, accum {accum}")
        means = {}
        for source, prefix in ((runs, ""), (published, "published ")):
            for version in ("nvidia", "flash"):
                mine = [
                    r
                    for r in source
                    if r["version"] == version
                    and r["accum"] == accum
                    and (prefix or r["kind"] == kind)
                ]
                name = prefix + version
                means[name], text = summarize(kind, name, mine)
                lines += text
        flash = means.pop("flash")
        if flash:
            lines += [ratio(kind, n, flash, m) for n, m in means.items() if m]
    return lines


def main():
    parser = argparse.ArgumentParser(description="Summarise the BERT-large logs")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    runs, unfinished = read_runs(args.folder)
    for name in unfinished:
        print(f"unfinished, ignored: {name}")
    if not runs:
        raise SystemExit("no finished run")
    with (args.folder / "runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(runs)
    path = args.folder / "published_mlperf.csv"
    published = read_published(path) if path.exists() else []
    print("\n".join(compare(runs, published)))


if __name__ == "__main__":
    main()
