"""Builds the HTML result pages and their figures from docs/data:  python application/docs/build.py

Tables and figures are computed from the data. The comments are written by hand: update them when data changes.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
DATA, FIG = HERE / "data", HERE / "figures"
UPDATED = "28 décembre 2026"
RES = ((1024, 512), (1536, 768), (2048, 1024), (2560, 1280))
SIZES = (("small", "S"), ("base", "B"), ("large", "L"))
ATT = {"naive": ("#f47230", "s", "naïve"), "sdpa": ("#00b894", "^", "SDPA"), "flash": ("#257de0", "o", "flash")}
FOCUS = {"pole": "poteau", "traffic light": "feu", "traffic sign": "panneau", "person": "piéton", "rider": "cycliste"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False})


def load(folder):
    records = [json.loads(p.read_text()) for p in sorted((DATA / folder).glob("*.json"))]
    for r in records:
        r["name"] = r.get("attention", "").split("-")[0]
    return records


def rows_of(path):
    with open(path) as f:
        return list(csv.DictReader(f))


L = {(r["model"], r["name"], r["resolution"][1]): r for r in load("latency")}
T = {(r["name"], r["frames"]): r for r in load("temporal")}
E = {(r["name"], r["length"]): r for r in load("equivalence")}
EVAL = load("evaluate")
SDPA = {r["resolution"][1]: r for r in EVAL if r["name"] == "sdpa"}
CAL = {p.stem.split("_")[-1]: json.loads(p.read_text()) for p in (DATA / "calibrate").glob("*.json")}


def ok(r):
    return r["status"] == "ok"


def ms(r):
    return r["latency_ms"]["median"] if ok(r) else None


def num(x, d=0):
    return "mémoire insuffisante" if x is None else f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


# ---------------------------------------------------------------- figures
def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)


def line(ax, xs, ys, att):
    color, marker, label = ATT[att]
    ax.plot(xs, ys, color=color, marker=marker, label=label)


def network_figure(name, value, ylabel, budget=False):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (size, letter) in zip(axes, SIZES):
        for att in ATT:
            line(ax, range(4), [value(L[size, att, w]) if ok(L[size, att, w]) else None for w, _ in RES], att)
        if budget:
            for limit in (100, 33):
                ax.axhline(limit, color="#777", linewidth=1, linestyle=":")
                ax.text(3.15, limit * 1.08, f"{limit} ms", ha="right", fontsize=8, color="#555")
        ax.set_yscale("log")
        ax.set_xticks(range(4), [f"{w}\n×{h}" for w, h in RES], fontsize=8)
        ax.set_title(f"EoMT-{letter}")
    axes[0].set_ylabel(ylabel)
    axes[0].legend(fontsize=8)
    save(fig, name)


def figures():
    FIG.mkdir(exist_ok=True)
    network_figure("temps_reseau", ms, "ms par image (log)", budget=True)
    network_figure("memoire_reseau", lambda r: r["peak_memory_mib"], "pic mémoire, Mio (log)")

    frames = sorted({f for _, f in T})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for att in ATT:
        line(axes[0], [f * 1600 for f in frames], [ms(T[att, f]) for f in frames], att)
        line(axes[1], [f * 1600 for f in frames], [T[att, f].get("peak_memory_mib") if ok(T[att, f]) else None for f in frames], att)
    for ax, title in zip(axes, ("temps (ms)", "pic mémoire (Mio)")):
        ax.set_title(title)
        ax.set_xlabel("tokens")
        ax.set_yscale("log")
    axes[0].legend(fontsize=8)
    save(fig, "longues_sequences")

    fig, ax = plt.subplots(figsize=(7.5, 4))
    for (name, french), color, marker in zip(FOCUS.items(), ("#257de0", "#f47230", "#00b894", "#d28e05", "#e24d8b"), "os^Dv"):
        ax.plot(range(4), [100 * SDPA[w]["iou"][name] for w, _ in RES], color=color, marker=marker, label=french)
    ax.plot(range(4), [100 * SDPA[w]["miou"] for w, _ in RES], color="#222", linewidth=3, label="moyenne 19 classes")
    ax.set_xticks(range(4), [f"{w}×{h}" for w, h in RES])
    ax.set_ylabel("IoU (%)")
    ax.legend(fontsize=8, ncol=2)
    save(fig, "iou_resolution")


# ---------------------------------------------------------------- same time budget (session E)
BL = [r for r in load("budget/latency") if ok(r)]
BE = {r["resolution"][1]: r for r in load("budget/evaluate") if r["images"] == 500}
BUDGET_ROWS = (159, 302, 453, 620, 1180)  # budgets where the naive one uses (almost) all of its time


def at_budget(att, budget):
    """(latency record, IoU record) of the largest size `att` fits in `budget` ms."""
    fits = [r for r in BL if r["name"] == att and r["latency_ms"]["mean"] <= budget]
    best = max(fits, key=lambda r: r["tokens"])
    return best, BE[best["resolution"][1]]


def budget_figure():
    budgets = range(92, 1201)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, title in zip(axes, ("miou", "focus_miou"), ("moyenne des 19 classes", "5 petites classes")):
        for att in ("naive", "flash"):
            color, _, label = ATT[att]
            ax.plot(budgets, [100 * at_budget(att, b)[1][key] for b in budgets], color=color, label=label)
        ax.set_title(title)
        ax.set_xlabel("budget par image (ms)")
        ax.set_ylabel("IoU (%)")
    axes[0].legend(fontsize=9)
    save(fig, "iou_budget")


def budget_table():
    rows = []
    for b in BUDGET_ROWS:
        (ln, en), (lf, ef) = at_budget("naive", b), at_budget("flash", b)
        size = lambda r: f'{r["resolution"][1]}×{r["resolution"][0]}'
        rows.append([f'{num(ln["latency_ms"]["mean"])} / {num(lf["latency_ms"]["mean"])}', size(ln), size(lf)]
                    + [f'{num(100 * en[k], 1)} → {num(100 * ef[k], 1)}' for k in ("miou", "focus_miou")])
    return table(["ms naïve / flash", "taille naïve", "taille flash", "mIoU", "5 petites classes"], rows)


# ---------------------------------------------------------------- pages
PAGES = (("index.html", "Vue d'ensemble"), ("attention.html", "1 · Justesse"), ("reseau.html", "2 · Réseau complet"),
         ("precision.html", "3 · Précision"), ("entrainement.html", "4 · Entraînement"),
         ("budget.html", "5 · À temps égal"),
         ("a_faire.html", "Problèmes et à faire"))
CSS = """body{margin:0;background:#f6f7f9;color:#18212c;font:16px/1.6 -apple-system,Segoe UI,Helvetica,Arial,sans-serif}
main{max-width:960px;margin:0 auto;padding:24px 18px 60px}h1{font-size:28px;margin:18px 0 4px}h2{font-size:20px;margin:34px 0 8px}
nav{display:flex;flex-wrap:wrap;gap:6px}nav a{background:#fff;border:1px solid #dde2e8;border-radius:6px;padding:4px 11px;text-decoration:none;color:#1f5fa8}
nav a.here{background:#18212c;color:#fff;border-color:#18212c}
img{max-width:100%;background:#fff;border:1px solid #dde2e8;border-radius:8px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:#fff;font-size:14px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #dde2e8;padding:6px 10px;text-align:left;vertical-align:top}th{color:#596574}
.tag{display:inline-block;font-size:12px;font-weight:600;border:1px solid;border-radius:99px;padding:0 9px;white-space:nowrap}
.ok{color:#0a6b1d}.doubt{color:#8a5300}.todo{color:#b3261e}.box{background:#fff;border:1px solid #dde2e8;border-left:4px solid #1f5fa8;border-radius:6px;padding:2px 16px}
.meta{color:#596574;font-size:14px}"""
OKT, DOUBT, TODO = ('<span class="tag ok">fiable</span>', '<span class="tag doubt">à confirmer</span>',
                    '<span class="tag todo">pas fait</span>')


def table(head, body):
    return ('<div class="scroll"><table><thead><tr>' + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body) + "</tbody></table></div>")


def img(name, alt):
    return f'<p><img src="figures/{name}.png" alt="{alt}"></p>'


def page(file, title, meta, body):
    nav = "".join(f'<a href="{f}"{" class=here" if f == file else ""}>{t}</a>' for f, t in PAGES)
    (HERE / file).write_text(f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} — FlashAttention</title><style>{CSS}</style></head>
<body><main><nav>{nav}</nav><h1>{title}</h1><p class="meta">{meta}</p>
{body}
</main></body></html>
""")


def build_pages():
    page("index.html", "FlashAttention sur caméra embarquée", f"État au {UPDATED}", f"""
<h2>Ce qu'on veut faire</h2>
<div class="box"><p>Appliquer FlashAttention (Dao et al., 2022) à des images prises depuis une voiture.
<b>Hypothèse :</b> à budget de temps par image fixé, l'attention fusionnée permet une résolution plus haute que l'attention
naïve, donc une meilleure détection des petits objets (panneaux, feux).</p></div>
<h2>Ce qu'il faut savoir avant de lire</h2>
<p><b>Partout, « flash » désigne le kernel des auteurs du papier</b> (4 juin 2022), et non un kernel écrit par nous.</p>
<h2>Ce qu'on a fait</h2>
<ul>
<li>Branché trois attentions (naïve, SDPA, flash) dans le segmenteur EoMT.</li>
<li>Mesuré sur Tesla T4 : temps, mémoire et part de l'attention (tailles S, B, L, quatre résolutions), longues séquences, justesse contre fp32.</li>
<li>Mesuré la précision (IoU) selon la résolution, avec un EoMT-L déjà entraîné sur Cityscapes.</li>
<li>Mesuré le coût d'un pas d'entraînement d'EoMT-S.</li>
<li>Comparé naïve et flash à temps égal : <a href="budget.html">tailles, IoU, images et vidéo</a>.</li>
<li>Vérifié pourquoi la naïve est plus lente à certaines longueurs.</li>
</ul>
<h2>Ce qui n'est pas de nous</h2>
<ul>
<li>Le kernel CUDA « flash » : les auteurs de FlashAttention.</li>
<li>L'attention naïve et l'enveloppe Python du kernel : le dossier <code>flash-attention-my-version/</code> du dépôt.</li>
<li>Le modèle EoMT et ses poids Cityscapes : <code>tue-mps/eomt</code>.</li>
</ul>
<h2>Où on en est</h2>""" + table(["Ce qui est demandé", "Ce qu'on a", "État"], [
        ["Sorties identiques à l'erreur fp16 près", 'erreur au plus 0,43 fois celle de la naïve : <a href="attention.html">justesse</a>', OKT],
        ["Mémoire dans un vrai réseau", '<a href="reseau.html">réseau complet</a>', OKT],
        ["Temps par image, flash contre naïve", '<a href="reseau.html">réseau complet</a>', OKT],
        ["Résolution maximale sous 33 ms", "ni la naïve ni flash ne tiennent à aucune résolution testée", DOUBT],
        ["Plus de détail à temps égal", 'vers 300 ms, +3,5 points sur les petites classes : <a href="budget.html">à temps égal</a>', OKT],
        ["Gain sur les petits objets", 'IoU selon la résolution : <a href="precision.html">précision</a>', OKT],
        ["Détection de panneaux (TT100K ou GTSDB)", "remplacée par de la segmentation sur Cityscapes", TODO],
        ["Entraînement d'un petit modèle", '<a href="entrainement.html">coût mesuré</a>, modèle pas entraîné', TODO],
        ["Démonstration sur vidéo", "vidéo de comparaison naïve / flash, calculée à l'avance", OKT]]) + """
<h2>Ce qu'on peut affirmer aujourd'hui</h2>
<ul>
<li>FlashAttention donne le même résultat que l'attention naïve, avec beaucoup moins de mémoire.</li>
<li>Agrandir l'image aide à voir les petits objets jusqu'à 1536×768, pas au-delà.</li>
<li>Sur T4, SDPA (l'attention fusionnée de PyTorch) est plus rapide que le kernel des auteurs dans le réseau.</li>
<li>À temps égal, flash permet une image plus grande et un meilleur IoU entre environ 100 et 600 ms avec EoMT-L ; rien sous 33 ms.</li>
</ul>
<h2>Ensuite</h2>
<p>Voir <a href="a_faire.html">les problèmes ouverts et la liste des tâches</a>.</p>""")

    lengths = sorted({n for a, n in E if a == "flash"})
    page("attention.html", "Justesse de l'attention", "Tenseurs aléatoires, Tesla T4, fp16 · « flash » = kernel des auteurs", f"""
<p><b>Question.</b> Les trois attentions donnent-elles le même résultat ? {OKT}</p>
<h2>Erreur maximale contre un calcul en fp32</h2>""" +
         table(["Tokens", "naïve fp16", "SDPA", "flash"], [[num(n), f'{E["flash", n]["naive_fp16_error"]["max"]:.1e}',
                f'{E["sdpa", n]["error"]["max"]:.1e}', f'{E["flash", n]["error"]["max"]:.1e}'] for n in lengths]) +
         "<p>Critère : au plus 2 fois l'erreur de la naïve. Respecté partout.</p>")

    body = []
    for size, letter in SIZES:
        for w, h in RES:
            r = [L[size, a, w] for a in ATT]
            body.append([letter, f"{w}×{h}"] + [num(ms(x)) for x in r] + [num(x.get("peak_memory_mib")) if ok(x) else "–" for x in r])
    frames = sorted({f for _, f in T})
    page("reseau.html", "Dans un réseau complet", "Segmenteur EoMT (tailles S, B, L) · Tesla T4, fp16, une image à la fois · « flash » = kernel des auteurs", f"""
<p><b>Question.</b> Dans un vrai modèle, que gagne-t-on en temps et en mémoire ?</p>
<h2>Mémoire {OKT}</h2>{img("memoire_reseau", "mémoire dans le réseau")}
<p>La mémoire de la naïve monte bien plus vite. Elle ne passe pas sur L en 2560×1280.</p>
<h2>Temps par image</h2>{img("temps_reseau", "temps par image")}
<p>{OKT} <b>flash et SDPA.</b> SDPA est plus rapide que flash à toutes les tailles.</p>
<p>{OKT} <b>naïve</b> (produits <code>matmul</code>). Dans le réseau, le nombre
de tokens (2 053 à 13 005) est toujours un multiple de 8 plus 5, et la naïve est alors plus lente sur T4. C'est pourquoi elle est
environ 1,6 fois plus lente ici à 12 805 tokens que dans le test des longues séquences à 12 800, alors que flash concorde. Les temps
sont ceux du réseau tel qu'il est, mais le rapport « naïve / flash » dépend de N.</p>
<h2>Vérification : la naïve selon la longueur N (T4, attention seule, 6 têtes)</h2>""" + table(
        ["N", "N modulo 8", "q·kᵀ ms", "p·v ms", "attention ms"],
        [[num(int(r["N"])), int(r["N"]) % 8, num(float(r["q_kT_ms"]), 2), num(float(r["p_v_ms"]), 2),
          num(float(r["attention_ms"]), 2)] for r in rows_of(DATA / "check_naive_size.csv")]) + """""" +
         table(["Modèle", "Résolution", "naïve ms", "SDPA ms", "flash ms", "naïve Mio", "SDPA Mio", "flash Mio"], body) + f"""
<h2>Longues séquences (plusieurs images mises bout à bout, blocs de S)</h2>{img("longues_sequences", "longues séquences")}
<p>La naïve manque de mémoire à 25 600 tokens, flash et SDPA restent sous 300 Mio. Dans ce test, flash n'est pas plus rapide
que la naïve.</p>""" +
         table(["Tokens", "naïve ms", "SDPA ms", "flash ms", "naïve Mio", "SDPA Mio", "flash Mio"], [[num(f * 1600)]
               + [num(ms(T[a, f])) for a in ATT] + [num(T[a, f].get("peak_memory_mib")) if ok(T[a, f]) else "–" for a in ATT] for f in frames]))

    classes = [[FOCUS.get(c, c)] + [num(100 * SDPA[w]["iou"][c], 1) for w, _ in RES] for c in SDPA[1024]["iou"]]
    parity = {(r["name"], r["resolution"][1]): r for r in EVAL if r["name"] in ("naive", "flash")}
    head = ["Résolution"] + [f"{w}×{h}" for w, h in RES]
    page("precision.html", "Précision selon la taille de l'image", "EoMT-L entraîné sur Cityscapes, image entière, fp16 · courbe mesurée avec SDPA sur 500 images", f"""
<p><b>Question.</b> Une image plus grande permet-elle de mieux reconnaître les petits objets ? {OKT}</p>
{img("iou_resolution", "IoU selon la résolution")}
<div class="box"><p><b>Oui jusqu'à 1536×768, non au-delà.</b> De 1024×512 à 1536×768 : poteau +6,7, feu +5,4, panneau +4,6,
piéton +4,5, cycliste +3,9 points. Explication probable, non vérifiée : le modèle a été entraîné sur des fenêtres de 1024, et
les objets trop agrandis ne ressemblent plus à ce qu'il a appris.</p></div>
<h2>L'attention ne change pas le résultat (50 images, mIoU)</h2>""" +
         table(head, [[ATT[a][2]] + [num(100 * parity[a, w]["miou"], 2) if ok(parity[a, w]) else "mémoire insuffisante"
                                     for w, _ in RES] for a in ("naive", "flash")]) +
         "<h2>Détail des 19 classes (%)</h2>" + table(["Classe"] + head[1:], classes +
         [["<b>moyenne</b>"] + [num(100 * SDPA[w]["miou"], 1) for w, _ in RES]]) +
         "<p>Le 84,2 annoncé pour ce modèle utilise un autre protocole (fenêtres de 1024), non comparable.</p>")

    page("budget.html", "À temps égal, naïve contre flash", "EoMT-L entraîné sur Cityscapes · Tesla T4, fp16 · IoU sur 500 images · « flash » = kernel des auteurs", f"""
<p><b>Question.</b> Avec le même temps par image, la taille permise par flash donne-t-elle une meilleure segmentation ? {OKT}</p>
<div class="box"><p><b>Oui, entre environ 100 et 600 ms.</b> Vers 300 ms : 1,6 fois plus de pixels, +3,5 points d'IoU sur les
petites classes et +2,9 sur les piétons. Avec un gros budget, l'écart disparaît : la naïve atteint elle aussi 1536×768, la
meilleure taille du modèle, et flash y arrive alors 2,3 fois plus vite.</p></div>
{img("iou_budget", "IoU selon le budget de temps")}
<p>Les marches viennent des onze tailles mesurées. Juste avant une marche de la naïve, l'écart paraît plus grand parce qu'elle
n'utilise pas tout son budget : le tableau ne garde que des budgets où elle l'utilise.</p>""" + budget_table() + """
<p>Naïve et flash, à taille égale, donnent le même mIoU à 0,01 point près (50 images, deux tailles).</p>
<h2>Ce qu'on voit sur les images</h2>
<p>La différence est discrète. Sur 20 images à 300 ms, flash seul a juste sur 3,2 % des pixels des petites classes, la naïve
seule sur 2,3 %, surtout sur les contours.</p>
<h2>Vidéo</h2>
<p>1200 images de la séquence stuttgart_02, naïve en 1024×512 contre flash en 1280×640 (environ 300 ms par image), calculée à
l'avance et rejouée à 17 images par seconde. Fichier : <code>results/5_budget_de_temps/video/comparison.mp4</code>.
La vidéo n'a pas de vérité terrain : elle montre où les sorties diffèrent, pas laquelle a raison.</p>""")

    cal = [("naive", "naïve"), ("flash", "flash (auteurs)"), ("sdpa", "SDPA")]
    page("entrainement.html", "Coût de l'entraînement", "EoMT-S, images 1024×1024, Tesla T4, fp16 · 55 pas mesurés par attention", f"""
<p><b>Question.</b> Que coûte un entraînement avec chaque attention ? {OKT}</p>""" +
         table(["Attention", "Secondes par pas", "Pic mémoire (Mio)"],
               [[t, num(CAL[a]["sec_per_step"], 1), num(CAL[a]["peak_memory_mib"])] for a, t in cal]) +
         f"""<p>Flash est 1,4 fois plus rapide que la naïve et prend 5 fois moins de mémoire. SDPA est plus rapide encore.</p>
<h2>Le modèle entraîné {TODO}</h2>
<p>Aucun modèle n'est encore entraîné. L'attention à utiliser reste à choisir. Le backward du kernel des auteurs de juin 2022
a une concurrence d'écriture sur dQ, corrigée plus tard (commit <code>ea38d3d2</code>) : ne pas entraîner avec sans ce correctif.</p>""")

    page("a_faire.html", "Problèmes ouverts et à faire", f"État au {UPDATED}", """
<h2>Problèmes ouverts</h2><ul><li><b>Le kernel « flash » n'est pas de nous.</b> Tout ce qui est « flash » est le code des auteurs de FlashAttention.</li><li><b>Aucun modèle entraîné.</b> L'entraînement avec SDPA a été arrêté : l'attention à utiliser n'avait pas été choisie ensemble.</li><li><b>Backward des auteurs non sûr.</b> Concurrence d'écriture sur dQ dans la version de juin 2022 : ne pas entraîner avec sans le correctif.</li><li><b>Pas de temps réel.</b> La comparaison porte sur EoMT-L, vers 300 ms par image (environ 3 images par seconde).</li><li><b>Écart avec le sujet.</b> Segmentation sur Cityscapes au lieu de la détection de panneaux (TT100K ou GTSDB).</li></ul>
<h2>À faire, dans l'ordre</h2><ol><li>Vérifier et mesurer notre kernel à côté de celui des auteurs.</li><li>Rédiger le rapport et la soutenance.</li></ol>""")


if __name__ == "__main__":
    figures()
    budget_figure()
    build_pages()
    print("written:", ", ".join(f for f, _ in PAGES))
