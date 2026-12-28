"""The A1 poster (594 × 841 mm, portrait):  python3 poster/v2/poster.py  ->  poster/v2/poster.pdf

Charts and tables come from the recorded results, through ../build.py and ../drafts/drafts.py.
The prose is written by hand: update it when the data changes.
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "drafts")]
import build as b  # noqa: E402
import drafts as d  # noqa: E402

SIZES = (("small", "S"), ("base", "B"), ("large", "L"))


def network_bars(title, field, unit_max, w=172, h=66):
    """Grouped bars, standard against FlashAttention, EoMT-S/B/L at 2048×1024."""
    left, pw = 11, w - 11 - 22
    out = [b.text(0, 6, title, 6.6, weight=700)]
    top = 13
    for size, name in SIZES:
        out.append(b.text(0, top + 8.5, name, 8, weight=700))
        for k, (attention, color) in enumerate((("naive", b.ORANGE), ("flash", b.BLUE))):
            v = field(b.app("latency", f"{size}_{attention}_2048x1024"))
            yy = top + k * 6.6
            out.append(b.rect(left, yy, pw * v / unit_max, 5.9, color, 0.8))
            out.append(b.text(left + pw * v / unit_max + 2, yy + 5, f"{v:,.0f}", 6.2))
        top += 17.5
    out.append(b.line(left, 11, left, h - 2, b.AXIS, 0.5))
    return b.svg(w, h, out, title)


def budget_table():
    rows = ""
    for budget in (160, 301, 452, 619, 1179):
        s = next(x for x in d.D["steps"] if x["budget"] == budget)
        n, f = s["naive"], s["flash"]
        mark = ' class="hi"' if budget == 301 else ""
        rows += (f"<tr{mark}><td>{n['ms']} / {f['ms']}</td><td>{n['size'].replace('x', '×')}</td>"
                 f"<td>{f['size'].replace('x', '×')}</td>"
                 f"<td>{100 * n['miou']:.1f} → <b>{100 * f['miou']:.1f}</b></td>"
                 f"<td>{100 * n['focus']:.1f} → <b>{100 * f['focus']:.1f}</b></td></tr>")
    return ("<table><tr><th>ms (std / Flash)</th><th>Standard</th><th>Flash</th><th>mIoU</th>"
            "<th>Small classes</th></tr>" + rows + "</table>")


FLASH_LEGEND = b.legend([(b.ORANGE, "standard attention"), (b.BLUE, "FlashAttention")])


EXAMPLES = "../../application/docs/figures/examples"


def examples_grid():
    """One row per example, one column per view."""
    head = "".join(f"<b>{n}</b>" for n in ("Camera image", "Ground truth", "Standard attention", "FlashAttention"))
    cells = "".join(f"<img src='{EXAMPLES}/{name}/tagged_{view}.png'>"
                    for name in ("1_sign_on_post", "2_no_entry_sign", "3_distant_pole", "4_bicycle_between_cars")
                    for view in ("input", "truth", "naive", "flash"))
    return f"<div class='grid'>{head}{cells}</div>"


def page():
    css = """
body { font: 6.2mm/1.25 "Gill Sans", "Helvetica Neue", sans-serif; padding: 9mm 24mm 5mm; justify-content: space-between }
header, .hero, .band { flex: none }
header { display: flex; justify-content: space-between; align-items: flex-end }
h1 { font-size: 21mm; line-height: 1.05; font-weight: 600 } header p { font-size: 9mm; margin: 2mm 0 0 }
header .who { text-align: right; font-size: 7.6mm; white-space: nowrap }
h2 { font-size: 10mm; font-weight: 600; line-height: 1.15; border-top: 1.4mm solid #0e2f5e; color: #0e2f5e;
  padding-top: 2mm; margin-bottom: 2.5mm }
h3 { font-size: 7.6mm; font-weight: 600; margin-bottom: 1.5mm }
p { margin-bottom: 2mm }
.take { background: #e8f0fb; padding: 2mm 4mm; margin: 0 }
.take b { color: #a3360a }
.hero { display: grid; grid-template-columns: 288mm 248mm; column-gap: 10mm }
.grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.2mm; margin-bottom: 2mm }
.grid img { width: 100%; display: block } .grid b { font-weight: 600; text-align: center; font-size: 6.8mm; line-height: 1.1 }
.under { margin-top: 1.5mm }
.repro .row svg { zoom: .86 } .repro > .row { justify-content: space-around }
.net .three > div > svg:first-child { margin-bottom: 0 } .under table { margin: 0 }
.code { text-align: center } .code img { width: 40mm; display: block } .code p { margin: 1mm 0 0; font-size: 5.6mm }
.paper .fig > svg { width: 74% !important; margin: 0 auto 1mm }
.hero .quad { gap: 3mm; margin: 0 } .quad figcaption { font-size: 6.8mm; margin-top: 1mm }
.hero aside { display: flex; flex-direction: column; justify-content: space-between }
.big b { display: block; font-size: 17mm; line-height: 1.05; color: #0e2f5e; font-weight: 600 }
.big { margin-bottom: 2mm }
.hero .legend { font-size: 5.4mm; margin: 0; gap: 1mm 3.6mm; flex-wrap: nowrap }
.two { display: grid; grid-template-columns: 266mm 266mm; column-gap: 14mm }
.three { display: grid; grid-template-columns: repeat(3, 172mm); column-gap: 15mm }
.row { display: flex; justify-content: space-between }
table { font-size: 6.4mm; margin: 1mm 0 2.5mm } th, td { padding: .55mm 2mm .55mm 0; white-space: nowrap }
tr.hi td { background: #e8f0fb }
.legend { font-size: 6mm; margin: 1mm 0 2mm }
.algo { font-size: 6.6mm !important; line-height: 6.7mm !important; margin: 1mm 0 }
.algo .step { width: 6mm }
.video img { width: 34mm }
.refs { font-size: 4.8mm }
"""
    key = b.legend(d.CLASSES + [("#00008e", "car"), ("#4682b4", "sky"), ("#000000", "not labelled")])

    header = (
        "<header><div><h1>Same time per image. FlashAttention sees more.</h1>"
        "<p>FlashAttention (Dao et al., 2022): we reproduce it, then use it to segment larger road images in the "
        "same time</p><p class='who'>Armand Coiffe and Titouan Brunel · MVA, Deep Learning course project</p></div>"
        "<div class='code'><img src='assets/qr_video.svg'><p>Watch the video</p></div></header>"
    )
    hero = (
        "<div class='band'><h2>Our main result: in the same time, FlashAttention takes a larger image</h2>"
        f"<div class='hero'><div>{examples_grid()}{key}</div><aside>"
        "<p>Road images cut into tokens make long sequences. Standard attention is slow on them, so the image has to "
        "be shrunk and small objects disappear.</p>"
        "<p>Left: in each row both get the <b>same time</b>. FlashAttention affords a larger input and finds what is "
        "in the dashed box. These are four of the clearest cases in 20 validation images, not typical ones.</p>"
        f"{d.tradeoff(248, 94)}"
        "<p style='margin:0'>EoMT-L, Tesla T4, 500 Cityscapes images. Each point is one input size. Small classes: "
        "pole, sign, light, person, rider.</p></aside></div>"
        f"<div class='two under'><div>{budget_table()}</div><div>"
        "<p><b>A catch we found:</b> in this network N is a multiple of 8 plus 5, where standard attention is up "
        "to 1.6× slower on a T4 than at the nearest multiple of 8. Part of the gap comes from that.</p>"
        "<p><b>Limits:</b> about 3 images per second at 300 ms, so not real time. The gain is mostly on outlines "
        "and distant objects. We did not train a model (published EoMT weights).</p></div></div></div>"
    )
    paper = (
        "<div class='band two paper'><section><h2>The paper: memory is the bottleneck</h2>"
        f"{d.PROBLEM}<div class='fig'>{b.standard_diagram()}</div>{d.PROBLEM_AFTER}"
        "<p class='take'><b>Idea of the paper:</b> make attention IO-aware, that is, count reads and writes "
        "to slow memory, not only arithmetic.</p></section>"
        "<section><h2>How FlashAttention works</h2>"
        "<p><b>Tiling:</b> cut Q, K, V into blocks that fit on chip; compute one block of S, use it, throw it away. "
        "<b>Recomputation:</b> keep only m and ℓ per row; the backward pass recomputes S. A running max and sum "
        "keep the softmax exact.</p>"
        f"<div class='fig'>{b.flash_diagram()}</div>{d.algorithm()}{d.AFTER_ALGO}</section></div>"
    )
    repro = (
        "<div class='band repro'><h2>Our reproduction: we get the paper’s speed and memory gains</h2>"
        "<h3>A100 40 GB: speedup over standard attention (forward + backward) and peak memory</h3>"
        f"<div class='row'><div><div class='row'>{''.join(b.speedup_chart(s, i == 0) for i, s in enumerate(b.SETTINGS))}</div>"
        f"{b.legend([(b.BLUE, 'our measurement'), (b.MUTED, 'paper, Figure 5')])}</div>{b.memory_chart()}</div>"
        f"<div class='two'><div>{b.t4_table()}"
        "<p><b>We coded the FlashAttention CUDA kernel</b>; the timings here use the authors’ one (batch 8, "
        "12 heads, d = 64, fp16). Below "
        "N = 1024 standard attention waits for the CPU, which inflates the ratio. Error against fp32: at most "
        "0.43× that of standard attention in fp16.</p></div>"
        f"<div><h3>BERT-large to 72.0% accuracy, 8 A100 80 GB</h3>{b.bert_table()}"
        "<p>Ours: 5 runs of the authors’ MLPerf code. Nvidia and authors: 10 published runs each, on their own "
        "machines. The speed gain matches theirs (1.06×); our gain in minutes could still be chance.</p></div></div>"
        + "</div>"
    )
    network = (
        "<div class='band net'><h2>Our measurements inside a segmentation network (EoMT-S, B, L on a Tesla T4)</h2>"
        "<div class='three'>"
        f"<div>{network_bars('Time per image (ms), 2048×1024', lambda r: r['latency_ms']['median'], 3500)}"
        f"{FLASH_LEGEND}<p>FlashAttention is 1.5 to 2.7× faster. Training EoMT-S: 7.0 s per step against 10.1 s.</p></div>"
        f"<div>{network_bars('Peak memory (MiB), 2048×1024', lambda r: r['peak_memory_mib'], 5700)}"
        f"{FLASH_LEGEND}<p>4.0 to 4.5× less memory. At 25,600 tokens (16 video frames at once) standard "
        "attention runs out of memory, FlashAttention does not, though it is not faster there.</p></div>"
        f"<div>{b.iou_chart()}<p>Small objects gain from larger images up to 1536×768, then lose. This is the "
        "room a faster attention can use. The attention does not change the output: within 0.01 point of mIoU "
        "(50 images).</p></div></div></div>"
    )
    refs = (
        "<p class='refs'>Dao, Fu, Ermon, Rudra, Ré. FlashAttention: Fast and Memory-Efficient Exact Attention with "
        "IO-Awareness, NeurIPS 2022. · Kerssies et al. Your ViT is Secretly an Image Segmentation Model (EoMT), CVPR "
        "2025. · Cordts et al. Cityscapes, CVPR 2016. · MLPerf Training v1.1 and v2.0 logs. · A100 kernel timings "
        "predate the authors’ backward race-condition fix. IoU against image width computed with PyTorch’s fused "
        "attention. · Code, data and video: github.com/Armanddevacc/FlashAttention, branch budget-de-temps.</p>"
    )
    return d.html(594, 841, css, header + hero + paper + repro + network + refs)


if __name__ == "__main__":
    (HERE / "poster.html").write_text(page())
    subprocess.run([b.CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={HERE / 'poster.pdf'}", (HERE / "poster.html").as_uri()],
                   check=True, capture_output=True)
    print("written", HERE / "poster.pdf")
