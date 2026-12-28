"""Three layout drafts for the poster:  python3 poster/drafts/drafts.py

Writes draft_A/B/C (.html, .pdf) here. Diagrams and A100/BERT numbers come from ../build.py; the
time-budget numbers from the recorded results in ../../../results/5_budget_de_temps.
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build as b  # noqa: E402

PAGE = HERE.parents[2] / "results/5_budget_de_temps/page/index.html"
D = json.JSONDecoder().raw_decode(PAGE.read_text().split("const D = ", 1)[1])[0]

# (time per image in ms, mean IoU of the five small classes in %), one point per image size
CURVES = {
    name: sorted({s[name]["size"]: (s[name]["ms"], 100 * s[name]["focus"]) for s in D["steps"]}.values())
    for name in ("naive", "flash")
}


# ---------------------------------------------------------------- the main graph
def tradeoff(w, h):
    left, right, top, bottom = 17, 6, 9, 19
    pw, ph = w - left - right, h - top - bottom

    def x(ms):
        return left + pw * ms / 1250

    def y(v):
        return top + ph * (1 - (v - 62) / 15)

    out = [b.text(0, 5, "IoU on small classes (%)", 6.4, color=b.MUTED)]
    for v in (64, 68, 72, 76):
        out += [b.line(left, y(v), left + pw, y(v), b.GRID), b.text(left - 2.5, y(v) + 2.1, v, 6, "end", b.MUTED)]
    out.append(b.line(left, y(62), left + pw, y(62)))
    for ms in (0, 300, 600, 900, 1200):
        out.append(b.text(x(ms), top + ph + 7.5, ms, 6, "middle", b.MUTED))
    out.append(b.text(left + pw / 2, top + ph + 16, "Time per image (ms), Tesla T4", 6.4, "middle", b.MUTED))
    for name, color in (("naive", b.ORANGE), ("flash", b.BLUE)):
        pts = [(x(ms), y(v)) for ms, v in CURVES[name]]
        out.append(b.polyline(pts, color, 1.3))
        out += [b.dot(*p, color, 2) for p in pts]

    def at(name, ms):
        return next(v for t, v in CURVES[name] if t == ms)

    # same time: vertical gap; same accuracy: horizontal gap
    n3, f3 = at("naive", 301), at("flash", 283)
    out += [
        b.line(x(292), y(n3), x(292), y(f3), b.INK, 0.7),
        b.text(x(312), y(n3) + 3.5, f"+{f3 - n3:.1f} points at ≈300 ms", 6.6, weight=700),
    ]
    top_iou, t_flash, t_naive = CURVES["flash"][-1][1], CURVES["flash"][-1][0], CURVES["naive"][-1][0]
    yy = y(top_iou) - 6
    out += [
        b.arrow(x(t_naive), yy, x(t_flash) + 1, yy, b.INK, 0.7),
        b.text(x((t_flash + t_naive) / 2), yy - 2.5,
               f"same accuracy, {t_naive / t_flash:.1f}× faster", 6.6, "middle", weight=700),
        b.text(x(65), y(75.7), "FlashAttention", 7, color=b.INK, weight=700),
        b.rect(x(65) - 6, y(75.7) - 4, 4, 4, b.BLUE),
        b.text(x(800), y(72.6), "Standard attention", 7, weight=700),
        b.rect(x(800) - 6, y(72.6) - 4, 4, 4, b.ORANGE),
        b.text(x(92) + 3, y(CURVES["naive"][0][1]) + 6, "768×384", 5.6, color=b.MUTED),
        b.text(x(t_naive), y(top_iou) + 8, "1536×768", 5.6, "end", b.MUTED),
    ]
    return b.svg(w, h, out, "Accuracy on small objects against time per image, standard attention and FlashAttention")


# ---------------------------------------------------------------- building blocks
def panel(name, caption, box=True):
    mark = ('<rect x="500" y="255" width="772" height="125" fill="none" stroke="#fff" stroke-width="7" '
            'stroke-dasharray="22 14"/>') if box else ""
    return (f'<figure><svg viewBox="0 0 1280 640" style="width:100%;height:auto">'
            f'<image href="assets/ex_{name}.png" width="1280" height="640"/>{mark}</svg>'
            f"<figcaption>{caption}</figcaption></figure>")


QUAD = ('<div class="quad">'
        + panel("input", "Camera image (crop)")
        + panel("truth", "Ground truth")
        + panel("naive", "<b>Standard</b>, 896×448, 159 ms")
        + panel("flash", "<b>FlashAttention</b>, 1024×512, 159 ms")
        + "</div>")

CLASSES = [("#804080", "road"), ("#464646", "building"), ("#6b8e23", "vegetation"), ("#770b20", "bicycle"),
           ("#dc143c", "person"), ("#999999", "pole"), ("#dcdc00", "sign"), ("#faaa1e", "light")]
KEY = b.legend(CLASSES)

EXAMPLE = ("Same 159 ms per image. Standard attention misses the row of parked bicycles (dashed box); "
           "FlashAttention, on a larger input, finds it, though coarsely. This is the clearest of 20 "
           "validation images, not a typical one.")

CURVE_NOTE = ("Each point is one input size. Attention does not change the output (within 0.01 point of mIoU "
              "on 50 images), it changes which size fits in the time. EoMT-L with published Cityscapes weights, "
              "500 images, fp16. Small classes: pole, sign, light, person, rider.")

PROBLEM = ("<p>On a modern GPU, computing is faster than moving data. Standard attention writes two N × N "
           "matrices, the scores S and the probabilities P, to GPU memory (HBM) and reads them back. HBM is "
           "over 10 times slower than the on-chip memory (SRAM).</p>")
PROBLEM_AFTER = ("<p>On GPT-2 medium, FlashAttention does <b>more</b> arithmetic (75 against 67 GFLOPs) but moves "
                 "9 times <b>less</b> data (4.4 against 40.3 GB), and runs in 7.3 ms instead of 41.7 (paper).</p>")
IDEA = ("<p>Cut Q, K and V into tiles small enough for the chip. Compute one block of S, use it at once, throw "
        "it away. A running maximum m and sum ℓ per row correct the softmax as new blocks arrive, so the result "
        "is exact, not approximate.</p>")
AFTER_ALGO = "<p>Memory traffic falls from Θ(Nd + N²) to Θ(N²d²/M), with M the size of the on-chip memory.</p>"


def algorithm():
    html = (HERE.parent / "template.html").read_text()
    start = html.index('<div class="algo">')
    return html[start:html.index("<p>Memory traffic", start)]


def speed_table():
    rows = ""
    for setting in b.SETTINGS:
        a100 = b.FIG5[setting, 4096]
        t4 = b.T4[setting, b.BOTH, 2048]
        rows += (f"<tr><th>{setting[0].upper() + setting[1:]}</th>"
                 f"<td><b>{float(a100['speedup']):.1f}×</b> <span>paper {float(a100['paper']):.1f}×</span></td>"
                 f"<td><b>{t4[0]:.1f}×</b> <span>paper {t4[1]:.1f}×</span></td></tr>")
    return ("<table><tr><th>Speedup, forward + backward</th><th>A100, N = 4096</th><th>T4, N = 2048</th></tr>"
            + rows + "</table>")


KERNEL_NOTE = ("<p>We ran the authors’ CUDA kernel with our own benchmarks. Baseline: attention written as "
               "separate PyTorch operations, as in the paper.</p>")
BERT_NOTE = ("<p>BERT-large trained to 72.0% on 8 A100s: 1.07× the sequences per second of Nvidia’s published "
             "runs (authors: 1.06×).</p>")
MEMORY = b.memory_chart()
LIMITS = ("<p>Not real time: about 3 images per second at 300 ms. The gain shows mostly on outlines and distant "
          "objects, and on some images standard attention does as well. We trained no model.</p>")
VIDEO = ('<div class="video"><img src="assets/qr.svg"><p><b>Video.</b> 1,200 frames of a Stuttgart drive, '
         "1024×512 (standard) against 1280×640 (FlashAttention) at about 300 ms per image, computed offline."
         "</p></div>")
AUTHORS = "Armand Coiffe and Titouan Brunel · Deep Learning course project"
REFS = ('<p class="refs">Dao, Fu, Ermon, Rudra, Ré. FlashAttention, NeurIPS 2022. · Kerssies et al. Your ViT is '
        "Secretly an Image Segmentation Model (EoMT), CVPR 2025. · Cordts et al. Cityscapes, CVPR 2016. · "
        "github.com/Armanddevacc/FlashAttention</p>")


# ---------------------------------------------------------------- styles
def base_css():
    html = (HERE.parent / "template.html").read_text()
    algo = html[html.index(".algo {"):html.index(".two {")]
    return """
* { box-sizing: border-box; margin: 0; padding: 0 }
svg { display: block; font-family: "Helvetica Neue", Arial, sans-serif }
body { color: #111; background: #fff; -webkit-print-color-adjust: exact; print-color-adjust: exact;
  overflow: hidden; display: flex; flex-direction: column }
p { margin: 0 0 3mm } figure svg { display: block }
.fig > svg { width: 100% !important; height: auto !important; margin: 2mm 0 4mm }
.quad { display: grid; grid-template-columns: 1fr 1fr; gap: 4mm; margin-bottom: 3mm }
figcaption { font-size: .85em; margin-top: 1.5mm }
.legend { display: flex; flex-wrap: wrap; gap: 1.5mm 6mm; font-size: .78em; margin-bottom: 3mm }
.legend i { display: inline-block; width: 4.5mm; height: 4.5mm; margin-right: 2mm; vertical-align: -.4mm }
table { border-collapse: collapse; width: 100%; font-size: .9em; margin: 2mm 0 4mm; font-variant-numeric: tabular-nums;
  border-top: .7mm solid #111; border-bottom: .7mm solid #111 }
th, td { text-align: left; padding: 1.5mm 2mm 1.5mm 0; font-weight: 400 } tr:first-child th { border-bottom: .3mm solid #111 }
td span { color: #555; font-size: .85em }
.video { display: flex; gap: 7mm; align-items: center } .video img { width: 46mm; flex: none }
.refs { font-size: 5.4mm; color: #444; margin: 0 }
""" + algo


def html(w, h, css, body):
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><style>@page {{size:{w}mm {h}mm; margin:0}}'
            f"html,body {{width:{w}mm;height:{h}mm}}{base_css()}{css}</style></head><body>{body}</body></html>")


def section(title, *parts):
    return f"<section><h2>{title}</h2>{''.join(parts)}</section>"


def fig(svg):
    return f'<div class="fig">{svg}</div>'


# ---------------------------------------------------------------- A: a paper on a wall (portrait)
def draft_a():
    css = """
body { font: 8.25mm/1.34 Charter, "STIX Two Text", serif; padding: 20mm 24mm 12mm }
header { text-align: center; border-bottom: .8mm solid #111; padding-bottom: 7mm; margin-bottom: 8mm }
h1 { font-size: 23mm; line-height: 1.1; font-weight: 700 } header p { font-size: 9.4mm; margin: 4mm 0 0 }
.cols { flex: 1; min-height: 0; column-count: 2; column-gap: 14mm; column-fill: auto }
h2 { font-size: 10.6mm; margin: 2mm 0 3mm; break-after: avoid }
.refs { border-top: .3mm solid #111; padding-top: 3mm }
p { text-align: justify; hyphens: auto }
"""
    body = (f"<header><h1>FlashAttention: more image in the same time</h1><p>{AUTHORS}</p></header><div class='cols'>"
            + section("1. Memory is the bottleneck", PROBLEM, fig(b.standard_diagram()), PROBLEM_AFTER)
            + section("2. How FlashAttention works", IDEA, fig(b.flash_diagram()), algorithm(), AFTER_ALGO)
            + section("3. Checking the paper", KERNEL_NOTE, speed_table(), fig(MEMORY), BERT_NOTE)
            + "<div style='break-before:column'></div>"
            + section("4. Road scenes, same time budget", fig(tradeoff(266, 150)), f"<p><b>Figure 3.</b> {CURVE_NOTE}</p>",
                      QUAD, KEY, f"<p><b>Figure 4.</b> {EXAMPLE}</p>")
            + section("5. Limits", LIMITS, VIDEO)
            + f"</div>{REFS}")
    return 594, 841, css, body


# ---------------------------------------------------------------- B: conference, three columns (landscape)
def draft_b():
    css = """
body { font: 8.2mm/1.32 "Avenir Next", "Helvetica Neue", sans-serif; padding: 14mm 15mm 9mm }
header { display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 7mm }
h1 { font-size: 21mm; line-height: 1.05; font-weight: 700 } header p { font-size: 8mm; margin: 0; text-align: right }
main { flex: 1; min-height: 0; display: grid; grid-template-columns: repeat(3, 1fr); column-gap: 8mm }
main > div { display: flex; flex-direction: column; justify-content: space-between; min-height: 0 }
h2 { font-size: 9.6mm; border-top: 2mm solid #111; padding-top: 2.5mm; margin-bottom: 3mm }
.quad { gap: 3mm } .video img { width: 52mm }
"""
    body = (f"<header><h1>FlashAttention: more image in the same time</h1><p>{AUTHORS.replace(' · ', '<br>')}</p></header>"
            "<main><div>"
            + section("Why it is slow", PROBLEM, fig(b.standard_diagram()), PROBLEM_AFTER)
            + section("How FlashAttention works", IDEA, fig(b.flash_diagram()), algorithm(), AFTER_ALGO)
            + "</div><div>"
            + section("Same time, larger image", fig(tradeoff(265, 205)), f"<p>{CURVE_NOTE}</p>")
            + section("What it changes on screen", QUAD, KEY, f"<p>{EXAMPLE}</p>")
            + "</div><div>"
            + section("We reproduce the speedups", KERNEL_NOTE, speed_table(), BERT_NOTE)
            + section("And the memory", fig(MEMORY))
            + section("Limits", LIMITS, VIDEO, REFS)
            + "</div></main>")
    return 841, 594, css, body


# ---------------------------------------------------------------- C: the image first (portrait)
def draft_c():
    css = """
body { font: 7.6mm/1.3 "Gill Sans", "Helvetica Neue", sans-serif; padding: 18mm 24mm 10mm; justify-content: space-between }
h1 { font-size: 27mm; line-height: 1.05; font-weight: 600 } header p { font-size: 10mm; margin: 3mm 0 0 }
h2 { font-size: 11.4mm; font-weight: 600; margin-bottom: 3mm; border-bottom: .6mm solid #111; padding-bottom: 1.5mm }
.cols { display: grid; grid-template-columns: 266mm 266mm; column-gap: 14mm }
.quad figcaption { font-size: 8mm } .quad { gap: 4mm; width: 456mm; margin: 0 auto 2mm }
body > div:first-of-type > .legend { justify-content: center }
header, .cols, body > div { flex: none }
"""
    body = (f"<header><h1>Same 159 ms per image. Only one finds the bicycles.</h1>"
            f"<p>FlashAttention fits a larger image in the same time. {AUTHORS}</p></header>"
            f"<div>{QUAD}{KEY}<p>{EXAMPLE}</p></div>"
            "<div class='cols'>"
            + section("The bottleneck", PROBLEM, fig(b.standard_diagram()))
            + section("The idea", IDEA, fig(b.flash_diagram()))
            + "</div><div class='cols'>"
            + section("The algorithm", algorithm(), AFTER_ALGO, KERNEL_NOTE, speed_table(), BERT_NOTE)
            + section("Over 500 images", fig(tradeoff(266, 132)), f"<p>{CURVE_NOTE}</p>", LIMITS, VIDEO)
            + f"</div>{REFS}")
    return 594, 841, css, body


if __name__ == "__main__":
    for name, draft in (("A", draft_a), ("B", draft_b), ("C", draft_c)):
        target = HERE / f"draft_{name}"
        target.with_suffix(".html").write_text(html(*draft()))
        subprocess.run([b.CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={target}.pdf", target.with_suffix(".html").as_uri()],
                       check=True, capture_output=True)
        print("written", target.with_suffix(".pdf"))
