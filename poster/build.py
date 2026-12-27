"""Builds the A1 poster from the recorded results:  .venv/bin/python poster/build.py

Writes poster.html, then poster.pdf with Google Chrome. Charts, tables and headline numbers are
computed from the data; the prose is written by hand, so update it when the data changes.
Lengths are in millimetres, in the page and in the figures.
"""

import csv
import io
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
BERT_COMMIT = "5e18572"  # branch bert-results: our 5 full runs
T4_COMMIT = "a938941"  # notebook with the complete Figure 8 output

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#5c5c5c", "#e7e7e7", "#c2c2c2"
SETTINGS = ["no mask, no dropout", "mask only", "mask + dropout"]
FWD, BOTH = "forward", "forward + backward"


# ---------------------------------------------------------------- data
def git_show(commit, path):
    return subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def rows(text):
    return list(csv.DictReader(io.StringIO(text)))


def results(name):
    return rows((ROOT / "results" / name).read_text())


FIG5 = {
    (r["setting"], int(r["N"])): r
    for r in results("figure5_NVIDIA-A100-SXM4-40GB.csv")
    if r["variant"] == "flash" and r["pass"] == BOTH
}
MEMORY = {
    (r["variant"], int(r["N"])): float(r["peak_mb"])
    for r in results("memory_NVIDIA-A100-SXM4-40GB.csv")
}


def t4_speedups():
    """(setting, pass, N) -> (ours, paper), from the output of bench.py in the notebook."""
    notebook = json.loads(git_show(T4_COMMIT, "nvidia_notebook.ipynb"))
    text = "".join(
        "".join(o.get("text", ""))
        for c in notebook["cells"]
        for o in c.get("outputs", [])
    )
    line = re.compile(
        r"^(no mask, no dropout|mask only|mask \+ dropout) +(forward(?: \+ backward)?) +"
        r"N= *(\d+) +flash .*? x([\d.]+) \[.*?paper x([\d.]+)",
        re.MULTILINE,
    )
    return {
        (s, p, int(n)): (float(a), float(b)) for s, p, n, a, b in line.findall(text)
    }


T4 = t4_speedups()
PUBLISHED = results("bert/published_mlperf.csv")
BERT = {
    "nvidia": [r for r in PUBLISHED if r["version"] == "nvidia"],
    "authors": [r for r in PUBLISHED if r["version"] == "flash"],
    "ours": rows(git_show(BERT_COMMIT, "results/bert/runs.csv")),
}


def bert(who, field):
    values = [float(r[field]) for r in BERT[who]]
    return statistics.mean(values), statistics.stdev(values)


def app(folder, name):
    return json.loads(
        (ROOT / "application/docs/data" / folder / f"{name}.json").read_text()
    )


def latency(size, attention, resolution="2048x1024"):
    return app("latency", f"{size}_{attention}_{resolution}")["latency_ms"]["median"]


# ---------------------------------------------------------------- drawing
def text(x, y, s, size=6.4, anchor="start", color=INK, weight=400, extra=""):
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" '
        f'fill="{color}" font-weight="{weight}" {extra}>{s}</text>'
    )


def rect(x, y, w, h, fill, rx=0, extra=""):
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
        f'fill="{fill}" rx="{rx}" {extra}/>'
    )


def line(x1, y1, x2, y2, color=AXIS, width=0.35, extra=""):
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{color}" stroke-width="{width}" {extra}/>'
    )


def arrow(x1, y1, x2, y2, color=INK, width=1.0):
    """The head is drawn by hand: SVG markers do not always survive the PDF export."""
    a = math.atan2(y2 - y1, x2 - x1)
    head = 3.6
    left = (x2 - head * math.cos(a - 0.45), y2 - head * math.sin(a - 0.45))
    right = (x2 - head * math.cos(a + 0.45), y2 - head * math.sin(a + 0.45))
    bx, by = x2 - 2.6 * math.cos(a), y2 - 2.6 * math.sin(a)
    points = (
        f"{x2:.2f},{y2:.2f} {left[0]:.2f},{left[1]:.2f} {right[0]:.2f},{right[1]:.2f}"
    )
    return (
        line(x1, y1, bx, by, color, width)
        + f'<polygon points="{points}" fill="{color}"/>'
    )


def polyline(points, color, width=1.1, extra=""):
    path = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return (
        f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="{width}" '
        f'stroke-linejoin="round" stroke-linecap="round" {extra}/>'
    )


def dot(x, y, color, r=1.9, hollow=False):
    fill, stroke = ("#fff", color) if hollow else (color, "#fff")
    return (
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="0.8"/>'
    )


def svg(w, h, body, label):
    return (
        f'<svg viewBox="0 0 {w} {h}" style="width:{w}mm;height:{h}mm" role="img" '
        f'aria-label="{label}">{"".join(body)}</svg>'
    )


def legend(items):
    return (
        '<div class="legend">'
        + "".join(f'<span><i style="background:{c}"></i>{n}</span>' for c, n in items)
        + "</div>"
    )


# ---------------------------------------------------------------- diagrams
def standard_diagram():
    w, h = 266, 93
    out = [
        rect(0, 0, w, 50, "#f3f3f1", 3),
        rect(0, 72, w, 21, "#e4effc", 3),
        text(5, 10, "GPU memory", 6.2, weight=700),
        text(5, 17.5, "1.5 TB/s", 6, color=MUTED),
        text(5, 81.5, "On-chip", 6.2, weight=700),
        text(5, 89, "19 TB/s", 6, color=MUTED),
    ]
    for i, name in enumerate("QKV"):
        x = 48 + i * 10
        out += [rect(x, 9, 8, 34, "#cfcfca", 1)]
        out += [text(x + 4, 28, name, 6, "middle", weight=700)]
    for x, name in ((98, "S"), (169, "P")):
        out += [
            rect(x, 8, 36, 36, ORANGE, 1.5),
            text(x + 18, 25, name, 10, "middle", INK, 700),
            text(x + 18, 35, "N × N", 6.4, "middle", INK),
        ]
    out += [rect(239, 9, 8, 34, "#cfcfca", 1)]
    out += [text(243, 28, "O", 6, "middle", weight=700)]
    for x, name in ((89, "matmul"), (160, "softmax"), (231, "matmul")):
        out += [
            rect(x - 15, 76.5, 30, 12, "#fff", 2),
            text(x, 84.6, name, 6.2, "middle"),
        ]
    # down: what is read; up: the operation whose result is written
    for x1, x2, label in ((62, 78, "Q, K"), (130, 149, "S"), (206, 226, "P, V")):
        out.append(arrow(x1, 45.5, x2, 75.5, INK))
        out.append(text(x1 + 0.4 * (x2 - x1) + 5, 57, label, 6, weight=700))
    transpose = "<tspan dy='-2' font-size='4.2'>T</tspan>"
    for x, label, color in (
        (101, f"S = QK{transpose}", ORANGE),
        (172, "P = softmax(S)", ORANGE),
        (243, "O = PV", INK),
    ):
        out.append(arrow(x, 75.5, x, 45.5, color, 1.6 if color == ORANGE else 1))
        out.append(text(x + 2.6, 68, label, 5.8, weight=700))
    return svg(
        w,
        h,
        out,
        "Standard attention writes S and P, two N by N matrices, to GPU memory",
    )


def flash_diagram():
    w, h = 266, 87
    out = [rect(0, 0, 98, h, "#f3f3f1", 3), rect(228, 0, 38, h, "#f3f3f1", 3)]
    out += [rect(119, 0, 88, h, "#e4effc", 3)]
    gx, gy, cell = 27, 22, 15
    for i in range(4):
        on_i, on_j = i == 1, i == 2
        out.append(
            rect(
                gx - 12,
                gy + i * cell + 0.4,
                9,
                cell - 0.8,
                BLUE if on_i else "#cfcfca",
                1,
            )
        )
        out.append(
            rect(
                gx + i * cell + 0.4,
                gy - 12,
                cell - 0.8,
                9,
                BLUE if on_j else "#cfcfca",
                1,
            )
        )
        out.append(
            rect(
                251, gy + i * cell + 0.4, 9, cell - 0.8, BLUE if on_i else "#cfcfca", 1
            )
        )
    out.append(
        rect(
            gx,
            gy,
            4 * cell,
            4 * cell,
            "none",
            0,
            f'stroke="{MUTED}" stroke-width=".6" stroke-dasharray="2.4 1.8"',
        )
    )
    out += [
        rect(gx + 2 * cell + 0.4, gy + cell + 0.4, cell - 0.8, cell - 0.8, BLUE, 1),
        text(gx - 15, gy + 32, "Q", 7, "end", weight=700),
        text(gx - 5, 17, "K,V", 7, "end", weight=700),
        text(gx + 30, gy + 44, "N × N", 6.4, "middle", MUTED),
        text(gx + 30, gy + 52, "never stored", 6.4, "middle", MUTED),
        arrow(gx + 3 * cell + 1, gy + 1.5 * cell, 118, gy + 1.5 * cell, BLUE, 1.6),
        arrow(208, gy + 1.5 * cell, 250, gy + 1.5 * cell, BLUE, 1.6),
        text(163, 11, "On-chip, one kernel", 7, "middle", weight=700),
        text(232, 12, "O, m, ℓ", 7, weight=700),
    ]
    steps = [
        (
            "1",
            "S<tspan dy='1.4' font-size='4.6'>ij</tspan><tspan dy='-1.4'> = Q</tspan><tspan dy='1.4' font-size='4.6'>i</tspan><tspan dy='-1.4'> K</tspan><tspan dy='1.4' font-size='4.6'>j</tspan><tspan dy='-3.6' font-size='4.6'>T</tspan>",
        ),
        ("2", "update max m, sum ℓ"),
        ("3", "rescale the old O<tspan dy='1.4' font-size='4.6'>i</tspan>"),
        (
            "4",
            "add P̃V<tspan dy='1.4' font-size='4.6'>j</tspan><tspan dy='-1.4'>, divide by ℓ</tspan>",
        ),
    ]
    for k, (n, s) in enumerate(steps):
        y = 27 + k * 16
        out += [
            f'<circle cx="128" cy="{y - 2.2}" r="4.3" fill="{BLUE}"/>',
            text(128, y, n, 6, "middle", "#fff", 700),
            text(136, y, s, 6.6),
        ]
    return svg(
        w,
        h,
        out,
        "FlashAttention computes one tile of the attention matrix at a time on chip",
    )


# ---------------------------------------------------------------- charts
def speedup_chart(setting, first):
    w, h, left, top, pw, ph = 113, 88, 14, 14, 84, 58
    ns = [128, 256, 512, 1024, 2048, 4096]
    x = {n: left + 5 + i * (pw - 10) / 5 for i, n in enumerate(ns)}

    def y(v):
        return top + ph * (1 - v / 8)

    out = [
        text(left, 7, setting[0].upper() + setting[1:], 7, weight=700),
        rect(left, top, (x[512] + x[1024]) / 2 - left, ph, "#f3f3f1"),
    ]
    for v in (0, 2, 4, 6, 8):
        out.append(line(left, y(v), left + pw, y(v), AXIS if v == 0 else GRID))
        out.append(text(left - 2, y(v) + 2.1, f"{v}×", 6, "end", MUTED))
    for n in ns:
        name = str(n) if n < 1024 else f"{n // 1024}K"
        out.append(text(x[n], top + ph + 7.5, name, 6, "middle", MUTED))
    out.append(
        text(left + pw / 2, top + ph + 15, "Sequence length N", 6, "middle", MUTED)
    )
    paper = [(x[n], y(float(FIG5[setting, n]["paper"]))) for n in ns]
    ours = [(x[n], y(float(FIG5[setting, n]["speedup"]))) for n in ns]
    out.append(polyline(paper, MUTED, 0.9))
    out += [dot(*p, MUTED, 1.7, True) for p in paper]
    out.append(polyline(ours, BLUE, 1.3))
    out += [dot(*p, BLUE, 2) for p in ours]
    out.append(
        text(
            ours[-1][0] + 3.6,
            ours[-1][1] - 0.6,
            f"{float(FIG5[setting, 4096]['speedup']):.1f}×",
            6.8,
            weight=700,
        )
    )
    out.append(
        text(
            paper[-1][0] + 3.6,
            paper[-1][1] + 5,
            f"{float(FIG5[setting, 4096]['paper']):.1f}×",
            6.4,
            color=MUTED,
        )
    )
    if first:
        out.append(text(left + 2.5, y(0.45), "CPU-bound", 5.8, color=MUTED))
    return svg(
        w, h, out, f"Speedup against sequence length, {setting}, ours and the paper"
    )


def memory_chart():
    w, h, left, top, pw, ph = 178, 88, 24, 14, 118, 58
    ns = [512, 1024, 2048, 4096]

    def x(n):
        return left + pw * n / 4300

    def y(v):
        return top + ph * (1 - v / 3300)

    out = [text(left - 20, 7, "Peak memory (MB), batch 2, 12 heads", 7, weight=700)]
    for v in (0, 1000, 2000, 3000):
        out.append(line(left, y(v), left + pw, y(v), AXIS if v == 0 else GRID))
        out.append(text(left - 2, y(v) + 2.1, f"{v:,}", 6, "end", MUTED))
    for n in ns:
        out.append(
            text(
                x(n),
                top + ph + 7.5,
                str(n) if n < 1024 else f"{n // 1024}K",
                6,
                "middle",
                MUTED,
            )
        )
    out.append(
        text(left + pw / 2, top + ph + 15, "Sequence length N", 6, "middle", MUTED)
    )
    for name, color, label in (("naive", ORANGE, "standard"), ("flash", BLUE, "Flash")):
        pts = [(x(n), y(MEMORY[name, n])) for n in ns]
        out.append(polyline(pts, color, 1.3))
        out += [dot(*p, color, 2) for p in pts]
        px, py = pts[-1]
        out.append(
            text(
                px + 5,
                py + (1 if name == "naive" else -5.5),
                f"{MEMORY[name, 4096]:,.0f}",
                7.4,
                weight=700,
            )
        )
        out.append(
            text(px + 5, py + (8 if name == "naive" else 0.8), label, 6.2, color=MUTED)
        )
    return svg(w, h, out, "Peak memory against sequence length")


ATTENTIONS = [("naive", ORANGE), ("flash", BLUE), ("sdpa-efficient", AQUA)]


def latency_chart():
    w, h, left, pw = 131, 92, 11, 92
    out = [text(0, 6, "Time per image (ms), 2048×1024", 6.6, weight=700)]
    top = 13
    for size, name in (("small", "S"), ("base", "B"), ("large", "L")):
        out.append(text(0, top + 14, name, 8, weight=700))
        for k, (attention, color) in enumerate(ATTENTIONS):
            v = latency(size, attention)
            bar = pw * v / 3500
            yy = top + k * 7.6
            out.append(
                f'<path d="M{left} {yy}h{bar - 1.2:.2f}q1.2 0 1.2 1.2v4.4q0 1.2 -1.2 1.2h-{bar - 1.2:.2f}z" fill="{color}"/>'
            )
            out.append(text(left + bar + 2, yy + 5.5, f"{v:,.0f}", 6.2))
        top += 27
    out.append(line(left, 11, left, 91, AXIS, 0.5))
    return svg(w, h, out, "Time per image for three model sizes and three attentions")


def iou_chart():
    w, h, left, top, pw, ph = 129, 92, 13, 13, 78, 62
    res = ["1024x512", "1536x768", "2048x1024", "2560x1280"]
    data = [app("evaluate", f"cityscapes-large_sdpa-efficient_{r}")["iou"] for r in res]

    def y(v):
        return top + ph * (1 - (v - 55) / 30)

    xs = [left + 5 + i * (pw - 10) / 3 for i in range(4)]
    out = [text(0, 6, "IoU (%) by image width, EoMT-L", 6.6, weight=700)]
    for v in (60, 70, 80):
        out.append(line(left, y(v), left + pw, y(v), GRID))
        out.append(text(left - 2, y(v) + 2.1, str(v), 6, "end", MUTED))
    out.append(line(left, y(55), left + pw, y(55)))
    for px, r in zip(xs, res):
        out.append(text(px, top + ph + 7.5, r.split("x")[0], 6, "middle", MUTED))
    out.append(
        text(left + pw / 2, top + ph + 15, "Image width (pixels)", 6, "middle", MUTED)
    )
    styles = (
        ("traffic sign", "sign", "#0e3d7e"),
        ("traffic light", "light", "#6a4ce2"),
        ("pole", "pole", "#8a8a86"),
    )
    for key, name, color in styles:
        pts = [(px, y(100 * d[key])) for px, d in zip(xs, data)]
        out.append(polyline(pts, color, 1.3))
        out += [dot(*p, color, 2) for p in pts]
        out.append(
            text(
                pts[1][0],
                pts[1][1] + (8.5 if key == "pole" else -4),
                f"{100 * data[1][key]:.1f}",
                6.4,
                "middle",
                weight=700,
            )
        )
        out.append(text(pts[-1][0] + 4.5, pts[-1][1] + 2.2, name, 6.6))
    return svg(w, h, out, "IoU of thin classes against image width")


# ---------------------------------------------------------------- tables
def t4_table():
    head = "".join(f"<th>{s[0].upper() + s[1:]}</th>" for s in SETTINGS)
    body = ""
    for p, name in ((FWD, "Forward"), (BOTH, "Forward + backward")):
        cells = "".join(
            "<td><b>{:.1f}×</b> <span>paper {:.1f}×</span></td>".format(*T4[s, p, 2048])
            for s in SETTINGS
        )
        body += f"<tr><th>{name}</th>{cells}</tr>"
    return f"<table><tr><th>T4, N = 2048</th>{head}</tr>{body}</table>"


def bert_table():
    speed = {w: bert(w, "seq_per_s")[0] for w in BERT}
    samples = {w: bert(w, "samples")[0] / 1e6 for w in BERT}
    minutes = {w: bert(w, "minutes") for w in BERT}

    def ratio(a, b):
        return f"<td><b>{a / b:.2f}×</b></td>"

    order = ("nvidia", "authors", "ours")
    return (
        "<table><tr><th></th><th>Nvidia</th><th>Authors</th><th>Ours</th><th>Ours vs Nvidia</th></tr>"
        + "<tr><th>Sequences / s</th>"
        + "".join(f"<td>{speed[w]:,.0f}</td>" for w in order)
        + ratio(speed["ours"], speed["nvidia"])
        + "</tr><tr><th>Samples needed</th>"
        + "".join(f"<td>{samples[w]:.2f}M</td>" for w in order)
        + ratio(samples["nvidia"], samples["ours"])
        + "</tr><tr><th>Minutes</th>"
        + "".join("<td>{:.1f} ± {:.1f}</td>".format(*minutes[w]) for w in order)
        + ratio(minutes["nvidia"][0], minutes["ours"][0])
        + "</tr></table>"
    )


def page():
    best = max(float(FIG5[s, 4096]["speedup"]) for s in SETTINGS)
    ours, nvidia = bert("ours", "minutes")[0], bert("nvidia", "minutes")[0]
    values = {
        "SPEEDUP": f"{best:.1f}×",
        "MEMORY": f"{MEMORY['naive', 4096] / MEMORY['flash', 4096]:.0f}×",
        "BERT_MIN": f"{ours:.1f} min",
        "BERT_NVIDIA": f"{nvidia:.1f}",
        "SDPA": f"{latency('large', 'flash') / latency('large', 'sdpa-efficient'):.1f}–"
        f"{latency('small', 'flash') / latency('small', 'sdpa-efficient'):.1f}×",
        "STANDARD_DIAGRAM": standard_diagram(),
        "FLASH_DIAGRAM": flash_diagram(),
        "SPEEDUP_CHARTS": "".join(
            speedup_chart(s, i == 0) for i, s in enumerate(SETTINGS)
        ),
        "SPEEDUP_LEGEND": legend(
            [(BLUE, "our measurement"), (MUTED, "paper, Figure 5")]
        ),
        "MEMORY_CHART": memory_chart(),
        "T4_TABLE": t4_table(),
        "BERT_TABLE": bert_table(),
        "LATENCY_CHART": latency_chart(),
        "LATENCY_LEGEND": legend(
            [(ORANGE, "standard"), (BLUE, "Flash"), (AQUA, "PyTorch SDPA")]
        ),
        "IOU_CHART": iou_chart(),
    }
    html = (HERE / "template.html").read_text()
    for key, value in values.items():
        html = html.replace("{{" + key + "}}", value)
    assert "{{" not in html, "a placeholder was not filled"
    return html


if __name__ == "__main__":
    (HERE / "poster.html").write_text(page())
    subprocess.run(
        [
            CHROME,
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={HERE / 'poster.pdf'}",
            (HERE / "poster.html").as_uri(),
        ],
        check=True,
        capture_output=True,
    )
    print("written to", HERE / "poster.pdf")
