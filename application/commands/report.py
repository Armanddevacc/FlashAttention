"""The report: python -m application report.

Writes RESULTS_DIR/report/report.html (one file, figures embedded) and summary.md (the scorecard as text).
Every figure and every row of the scorecard is computed from the JSON files of the other commands, so a
missing measurement leaves a gap, never an invented value.
"""

import base64
import io
import json
from html import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from application.budget import pick_resolutions
from application.cityscapes import FOCUS_CLASSES, NAMES
from application.paths import RESULTS_DIR
from application.runlog import read_results

BUDGETS_MS = (33.0, 100.0)  # the proposal's 33 ms (30 images/s) and the roadmap's 100 ms for a T4
PARITY_MIOU = 0.001  # two attentions that compute the same function must give mIoU within 0.1 point
COLORS = {"naive": "#c0504d", "sdpa": "#4d9a57", "flash": "#1f5fa8"}  # sdpa-efficient etc. share the green
PASS, FAIL, MISSING = "PASS", "FAIL", "n/a"
SIZE_ORDER = {"small": 0, "base": 1, "large": 2}


def sizes_of(records: list) -> list:
    return sorted({r["model"] for r in records}, key=SIZE_ORDER.get)


def add_arguments(parser):
    pass


def color(label: str) -> str:
    return COLORS[label.split("-")[0]]


def by(records: list, key: str) -> dict:
    groups = {}
    for r in records:
        groups.setdefault(r[key], []).append(r)
    return groups


def ok(records: list) -> list:
    return [r for r in records if r.get("status") == "ok"]


def calibrations() -> dict:
    """{(size, attention): {"sec_per_step", "peak_memory_mib"}} from calibrate_<size>_<attention>.json."""
    found = {}
    for path in sorted((RESULTS_DIR / "calibrate").glob("calibrate_*.json")):
        _, size, attention = path.stem.split("_", 2)
        found[(size, attention)] = json.loads(path.read_text())
    return found


# ---------------------------------------------------------------- scorecard

def largest_common(records: list, a: str, b: str):
    """(record of a, record of b) at the largest token count where both ran, or None."""
    ra = {r["tokens"]: r for r in ok(records) if r["attention"] == a}
    rb = {r["tokens"]: r for r in ok(records) if r["attention"] == b}
    common = sorted(set(ra) & set(rb))
    return (ra[common[-1]], rb[common[-1]]) if common else None


def scorecard(latency, equivalence, evaluation, temporal, training) -> list:
    """Rows (what is checked, measured value, verdict, why this criterion)."""
    rows = []

    fp16 = [r for r in equivalence if r["attention"] == "flash" and r["dtype"] == "float16"]
    if fp16:
        worst = max(r["error"]["max"] / r["naive_fp16_error"]["max"] for r in fp16)
        rows.append(("Kernel accuracy, N up to " + str(max(r["length"] for r in fp16)),
                     f"worst max error = {worst:.2f} x naive fp16",
                     PASS if all(r["at_most_twice_naive"] for r in fp16) else FAIL,
                     "criterion of the kernel repository: at most 2 x the error of naive fp16"))
    else:
        rows.append(("Kernel accuracy", "no measurement", MISSING, "run `equivalence`"))

    for size, records in sorted(by(latency, "model").items(), key=lambda item: SIZE_ORDER[item[0]]):
        pair = largest_common(records, "naive", "flash")
        if pair:
            naive, flash = pair
            speedup = naive["latency_ms"]["mean"] / flash["latency_ms"]["mean"]
            memory = naive["peak_memory_mib"] / flash["peak_memory_mib"]
            rows.append((f"Speed and memory, EoMT-{size}, {naive['tokens']} tokens",
                         f"flash is x{speedup:.2f} faster, x{memory:.2f} less memory than naive",
                         PASS if speedup > 1 else FAIL, "the kernel has to beat the naive baseline"))
        pair = largest_common(records, "sdpa-efficient", "flash")
        if pair:
            sdpa, flash = pair
            rows.append((f"Flash against SDPA, EoMT-{size}, {sdpa['tokens']} tokens",
                         f"flash / SDPA latency = {flash['latency_ms']['mean'] / sdpa['latency_ms']['mean']:.2f}",
                         MISSING, "information only: SDPA is the best fused attention PyTorch has on a T4"))
        for budget in BUDGETS_MS:
            best = pick_resolutions(records, budget)
            tokens = {name: r["tokens"] for name, r in best.items()}
            if "flash" in tokens:
                gained = tokens["flash"] > tokens.get("naive", 0)
                rows.append((f"Resolution under {budget:.0f} ms, EoMT-{size}",
                             ", ".join(f"{n}: {r['resolution'][1]}x{r['resolution'][0]}" for n, r in sorted(best.items())),
                             PASS if gained else FAIL, "the point of the project: more pixels in the same time"))
            else:
                rows.append((f"Resolution under {budget:.0f} ms, EoMT-{size}", "flash does not reach the budget", FAIL,
                             "the point of the project: more pixels in the same time"))
        oom = sorted({r["attention"] for r in records if r["status"] == "oom"})
        if oom:
            rows.append((f"Out of memory, EoMT-{size}", ", ".join(oom), MISSING, "attentions that did not fit on the T4"))

    for model, records in sorted(by(ok(evaluation), "model").items()):
        same = {}
        for r in records:
            same.setdefault((tuple(r["resolution"]), r["images"]), []).append(r)
        gaps = [max(x["miou"] for x in g) - min(x["miou"] for x in g) for g in same.values() if len(g) > 1]
        if gaps:
            rows.append((f"Same accuracy for every attention, {model}", f"largest mIoU gap = {100 * max(gaps):.3f} points",
                         PASS if max(gaps) <= PARITY_MIOU else FAIL,
                         f"same function, so the gap must stay within {100 * PARITY_MIOU:.1f} point"))
        curve = {}
        for r in records:
            if r["images"] == max(x["images"] for x in records):
                curve.setdefault(r["tokens"], r["focus_miou"])
        if len(curve) > 1:
            low, high = min(curve), max(curve)
            rows.append((f"Detail gained by resolution, {model}",
                         f"IoU of {', '.join(FOCUS_CLASSES)}: {100 * curve[low]:.1f} -> {100 * curve[high]:.1f}",
                         PASS if curve[high] > curve[low] else FAIL, "the hypothesis: more pixels give more detail on small classes"))

    for size in sorted({s for s, _ in training}, key=SIZE_ORDER.get):
        speed = {a: training[(s, a)]["sec_per_step"] for s, a in training if s == size}
        if "naive" in speed and "flash" in speed:
            rows.append((f"Training speed, EoMT-{size}", f"{speed['naive']:.2f} s/step naive, {speed['flash']:.2f} s/step flash",
                         PASS if speed["flash"] < speed["naive"] else FAIL, "same data and seed, 60 optimizer steps"))

    for attention, records in sorted(by(temporal, "attention").items()):
        frames = [r["frames"] for r in records if r["status"] == "ok"]
        rows.append((f"Plan B, most frames in one sequence, {attention}", str(max(frames)) if frames else "none", MISSING,
                     "systems benchmark only, no accuracy"))
    return rows


# ---------------------------------------------------------------- figures

def to_html(fig) -> str:
    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", dpi=130)
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}" alt="">'


def per_size(latency, y_of, ylabel, logy=True, budgets=False, baseline=None):
    sizes = sizes_of(latency)
    if not sizes:
        return ""
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.6 * len(sizes), 3.8), squeeze=False)
    for ax, size in zip(axes[0], sizes):
        records = [r for r in latency if r["model"] == size]
        for name, group in sorted(by(ok(records), "attention").items()):
            points = sorted((r["tokens"], y_of(r)) for r in group if y_of(r) is not None)
            if baseline:
                ref = {r["tokens"]: y_of(r) for r in ok(records) if r["attention"] == baseline}
                points = [(t, ref[t] / y) for t, y in points if t in ref]
            if points:
                ax.plot(*zip(*points), marker="o", color=color(name), label=name)
        for budget in BUDGETS_MS if budgets else ():
            ax.axhline(budget, color="#888", linestyle="--", linewidth=1)
        if baseline:
            ax.axhline(1, color="#888", linestyle="--", linewidth=1)
        ax.set(title=f"EoMT-{size}", xlabel="tokens (patches)", ylabel=ylabel)
        ax.set_yscale("log" if logy else "linear")
        ax.grid(alpha=0.3)
        ax.legend()
    return to_html(fig)


def resolution_bars(latency):
    sizes = sizes_of(latency)
    if not sizes:
        return ""
    fig, axes = plt.subplots(1, len(BUDGETS_MS), figsize=(5 * len(BUDGETS_MS), 3.8), squeeze=False)
    for ax, budget in zip(axes[0], BUDGETS_MS):
        names = sorted({r["attention"] for r in latency})
        width = 0.8 / len(names)
        for i, name in enumerate(names):
            heights = [pick_resolutions([r for r in latency if r["model"] == s], budget).get(name, {"tokens": 0})["tokens"] for s in sizes]
            ax.bar(np.arange(len(sizes)) + i * width, heights, width, color=color(name), label=name)
        ax.set_xticks(np.arange(len(sizes)) + 0.4 - width / 2, [f"EoMT-{s}" for s in sizes])
        ax.set(title=f"largest image within {budget:.0f} ms", ylabel="tokens (patches)")
        ax.legend()
    return to_html(fig)


def accuracy_figure(evaluation):
    html = ""
    for model, records in sorted(by(ok(evaluation), "model").items()):
        full = max(r["images"] for r in records)
        records = [r for r in records if r["images"] == full]
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
        for name, group in sorted(by(records, "attention").items()):
            group = sorted(group, key=lambda r: r["tokens"])
            left.plot([r["tokens"] for r in group], [100 * r["miou"] for r in group], marker="o", color=color(name), label=f"{name}: all classes")
            left.plot([r["tokens"] for r in group], [100 * r["focus_miou"] for r in group], marker="s", linestyle="--", color=color(name), label=f"{name}: small classes")
        left.set(title=f"{model} ({full} images)", xlabel="tokens (patches)", ylabel="mean IoU (%)")
        left.legend(fontsize=7)
        left.grid(alpha=0.3)
        group = sorted(by(records, "attention").values(), key=len)[-1]
        for cls in FOCUS_CLASSES:
            group = sorted(group, key=lambda r: r["tokens"])
            right.plot([r["tokens"] for r in group], [100 * r["iou"][cls] for r in group], marker="o", label=cls)
        right.set(title=f"IoU of the small classes ({group[0]['attention']})", xlabel="tokens (patches)", ylabel="IoU (%)")
        right.legend(fontsize=8)
        right.grid(alpha=0.3)
        html += to_html(fig)

        resolutions = sorted({(r["tokens"], r["resolution"][1], r["resolution"][0]) for r in group})
        matrix = np.array([[100 * next(r for r in group if r["tokens"] == t)["iou"][n] for t, _, _ in resolutions] for n in NAMES])
        fig, ax = plt.subplots(figsize=(1.2 * len(resolutions) + 3, 6))
        image = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=100)
        ax.set_xticks(range(len(resolutions)), [f"{w}x{h}" for _, w, h in resolutions])
        ax.set_yticks(range(len(NAMES)), NAMES)
        for i in range(len(NAMES)):
            for j in range(len(resolutions)):
                ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center", color="white", fontsize=7)
        ax.set_title(f"{model}: IoU (%) per class and resolution")
        fig.colorbar(image)
        html += to_html(fig)
    return html


def equivalence_figure(equivalence):
    fp16 = [r for r in equivalence if r["dtype"] == "float16"]
    if not fp16:
        return ""
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, group in sorted(by(fp16, "attention").items()):
        group = sorted(group, key=lambda r: r["length"])
        ax.plot([r["length"] for r in group], [r["error"]["max"] for r in group], marker="o", color=color(name), label=name)
    group = sorted({r["length"]: r["naive_fp16_error"]["max"] for r in fp16}.items())
    ax.plot(*zip(*group), color="#888", linestyle="--", label="naive fp16 (the reference error)")
    ax.set(xlabel="sequence length N", ylabel="max error against fp32", xscale="log", yscale="log", title="Output error")
    ax.grid(alpha=0.3)
    ax.legend()
    return to_html(fig)


def training_figure(training):
    if not training:
        return ""
    fig, ax = plt.subplots(figsize=(5, 3.6))
    keys = sorted(training)
    ax.bar(range(len(keys)), [training[k]["sec_per_step"] for k in keys], color=[color(a) for _, a in keys])
    ax.set_xticks(range(len(keys)), [f"{s}\n{a}" for s, a in keys])
    ax.set(ylabel="seconds per optimizer step", title="Training speed")
    return to_html(fig)


# ---------------------------------------------------------------- assembly

STYLE = """body{font:15px/1.5 Arial,Helvetica,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#111}
h1{border-bottom:1px solid #ccc}h2{margin-top:2.2rem}table{border-collapse:collapse;width:100%;font-size:.9em}
td,th{border-bottom:1px solid #ddd;padding:5px 9px;text-align:left;vertical-align:top}th{border-bottom:1.5px solid #111}
.PASS{color:#1a7f37;font-weight:700}.FAIL{color:#cf222e;font-weight:700}.n\\/a{color:#777}img{max-width:100%}"""


def run(args):
    out = RESULTS_DIR / "report"
    out.mkdir(parents=True, exist_ok=True)
    latency, equivalence = read_results("latency"), read_results("equivalence")
    evaluation, temporal = read_results("evaluate"), read_results("temporal")
    training = calibrations()

    rows = scorecard(latency, equivalence, evaluation, temporal, training)
    table = "".join(
        f"<tr><td>{escape(what)}</td><td>{escape(value)}</td><td class='{verdict.replace('/', chr(92) + '/')}'>{verdict}</td><td>{escape(why)}</td></tr>"
        for what, value, verdict, why in rows
    )
    sections = [
        ("Scorecard", f"<table><tr><th>Checked</th><th>Measured</th><th></th><th>Why</th></tr>{table}</table>"),
        ("Latency per image (dashed: 33 and 100 ms)", per_size(latency, lambda r: r["latency_ms"]["mean"], "ms", budgets=True)),
        ("Speed-up over naive attention", per_size(latency, lambda r: r["latency_ms"]["mean"], "naive time / time", logy=False, baseline="naive")),
        ("Peak memory", per_size(latency, lambda r: r["peak_memory_mib"], "MiB")),
        ("Share of the time spent in attention", per_size(latency, lambda r: None if r["attention_share"] is None else 100 * r["attention_share"], "% of the forward pass", logy=False)),
        ("Largest image within the budget", resolution_bars(latency)),
        ("Accuracy against resolution", accuracy_figure(evaluation)),
        ("Does the kernel compute the same output?", equivalence_figure(equivalence)),
        ("Training speed", training_figure(training)),
        ("Plan B: T frames as one sequence (latency, then memory)",
         per_size([dict(r, model="S") for r in temporal], lambda r: r["latency_ms"]["mean"], "ms")
         + per_size([dict(r, model="S") for r in temporal], lambda r: r["peak_memory_mib"], "MiB")),
    ]
    page = "".join(f"<h2>{title}</h2>{body or '<p>no measurement yet</p>'}" for title, body in sections)
    (out / "report.html").write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Report</title><style>{STYLE}</style></head>"
                                     f"<body><h1>Results</h1>{page}</body></html>")
    (out / "summary.md").write_text("# Scorecard\n\n| checked | measured | verdict | why |\n|---|---|---|---|\n"
                                    + "\n".join(f"| {w} | {v} | {d} | {y} |" for w, v, d, y in rows) + "\n")
    print(f"report in {out / 'report.html'}")
