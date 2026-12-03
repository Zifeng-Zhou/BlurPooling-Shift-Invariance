"""Build poster/poster.pptx (36 x 24 in, editable) from the saved results.
Run from the repository root:  python poster/build_poster.py
Then export to PDF, e.g.  soffice --headless --convert-to pdf poster/poster.pptx --outdir poster
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

HERE = Path(__file__).parent
FIGDIR = HERE / "figures"
NAVY, TEAL, GREY, BODY = "173548", "106679", "455B69", "203342"
ORANGE, LIGHT = "CE592F", "EFF5F6"
FONT = "Arial"


def rgb(h):
    return RGBColor.from_string(h)


# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#" + BODY, "text.color": "#" + BODY,
                     "xtick.color": "#" + BODY, "ytick.color": "#" + BODY, "pdf.fonttype": 42})


def paired():
    with open("results/paired_pp.csv", newline="") as f:
        return [r for r in csv.DictReader(f) if r["subset"] == "full" and r["comparison"] == "D-B"]


def fig_flips(rows):
    fig, ax = plt.subplots(figsize=(7.6, 2.8))
    dist = [1, 2, 4]
    for k, (border, col, lab) in enumerate([("reflect", "#" + NAVY, "Reflected border"),
                                            ("mean", "#" + ORANGE, "Mean-filled border")]):
        means = []
        for i, m in enumerate(dist):
            v = [-float(r["flip_rate"]) for r in rows if r["border"] == border and int(r["pixels"]) == m]
            x = i + (k - .5) * .3
            ax.scatter([x - .06, x, x + .06], v, s=40, color=col, zorder=3)
            ax.plot([x - .12, x + .12], [np.mean(v)] * 2, color=col, lw=3)
            ax.text(x, max(v) + .35, f"{np.mean(v):.2f}", ha="center", fontsize=14, color=col, weight="bold")
            means.append(np.mean(v))
        ax.plot([i + (k - .5) * .3 for i in range(3)], means, color=col, lw=1, alpha=.5, label=lab)
    ax.axhline(0, color="#999", lw=1)
    ax.set_xticks(range(3), ["1 pixel", "2 pixels", "4 pixels"])
    ax.set_ylabel("Fewer flips with blur\n(percentage points)")
    ax.set_ylim(-1.2, 7.4)
    ax.legend(frameon=False, loc="upper right", fontsize=14)
    fig.tight_layout()
    return save(fig, "flips")


def fig_accuracy(rows):
    fig, ax = plt.subplots(figsize=(7.6, 2.2))
    sel = [r for r in rows if r["border"] == "reflect" and int(r["pixels"]) == 1]
    ax.axhspan(-1, 3, color="#" + LIGHT, zorder=0)
    ax.axhline(-1, color="#" + ORANGE, lw=1.5, ls="--")
    ax.text(1.83, -1.07, "allowed loss: 1 point", color="#" + ORANGE, fontsize=13, ha="right", va="top")
    ax.axhline(0, color="#999", lw=1)
    for j, (key, lab) in enumerate([("clean_accuracy", "Clean"), ("shifted_accuracy", "Shifted")]):
        v = [float(r[key]) for r in sorted(sel, key=lambda r: r["seed"])]
        ax.scatter([j - .08, j, j + .08], v, s=50, color="#" + NAVY, zorder=3)
        ax.plot([j - .16, j + .16], [np.mean(v)] * 2, color="#" + NAVY, lw=3)
        ax.text(j + .22, np.mean(v), f"mean {np.mean(v):+.2f}", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["Clean accuracy", "Shifted accuracy"])
    ax.set_xlim(-.4, 1.85); ax.set_ylim(-1.4, 1.2)
    ax.set_ylabel("Blur minus\nstandard (pp)")
    fig.tight_layout()
    return save(fig, "accuracy")


def fig_pooling():
    x = np.zeros(16); x[7] = 1
    s = np.zeros(16); s[8] = 1

    def mp(v): return v.reshape(-1, 2).max(1)

    def mbp(v):
        a = np.maximum(v[:-1], v[1:]); a = np.concatenate([a[1:2], a, a[-2:-1]])
        return np.convolve(a, [.25, .5, .25], "valid")[::2]
    rows = [("Feature row: one strong edge response", x, s, None),
            ("Standard max pool", mp(x), mp(s), 2.0),
            ("Max blur pool", mbp(x), mbp(s), 1.0)]
    fig, axes = plt.subplots(3, 1, figsize=(7.4, 3.7), sharey=True)
    for ax, (t, a, b, c) in zip(axes, rows):
        n = np.arange(len(a))
        ax.bar(n - .2, a, .38, color="#" + NAVY, label="Original")
        ax.bar(n + .2, b, .38, color="#" + ORANGE, label="Moved 1 pixel")
        ax.set_title(t + ("" if c is None else f":  output changes by {c:.1f}"), loc="left", fontsize=15)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_ylim(0, 1.2)
        ax.spines["left"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=13, loc="upper left")
    fig.tight_layout(h_pad=.5)
    return save(fig, "pooling")


def save(fig, name):
    FIGDIR.mkdir(exist_ok=True)
    path = FIGDIR / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- slide helpers
def box(slide, x, y, w, h, paras, size=26, color=BODY, anchor=MSO_ANCHOR.TOP, name=None):
    """paras: list of str or (str, dict) or list of runs [(text, dict)]."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name: tb.name = name
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(.05); tf.margin_top = tf.margin_bottom = Inches(.03)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        runs = para if isinstance(para, list) else [para]
        opts0 = {}
        for r in runs:
            text, o = (r, {}) if isinstance(r, str) else r
            opts0 = opts0 or o
            run = p.add_run(); run.text = text
            f = run.font; f.name = FONT; f.size = Pt(o.get("size", size)); f.bold = o.get("bold", False)
            f.italic = o.get("italic", False); f.color.rgb = rgb(o.get("color", color))
        p.space_after = Pt(opts0.get("after", 8)); p.alignment = opts0.get("align", PP_ALIGN.LEFT)
    return tb


def heading(slide, x, y, w, text):
    box(slide, x, y, w, .8, [(text, {"size": 44, "bold": True, "color": TEAL})], name=text)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + .82), Inches(w), Inches(.05))
    line.fill.solid(); line.fill.fore_color.rgb = rgb(TEAL); line.line.fill.background()
    return y + 1.0


def bullets(slide, x, y, w, h, items, size=26):
    paras = []
    for it in items:
        runs = it if isinstance(it, list) else [it]
        first = ("•  ", {"size": size, "color": TEAL, "bold": True, "after": 10})
        paras.append([first] + [(r, {"size": size}) if isinstance(r, str) else (r[0], {"size": size, **r[1]}) for r in runs])
    return box(slide, x, y, w, h, paras, size=size)


def picture(slide, path, x, y, w):
    """Place an image at width w and return its height in inches."""
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w))
    return pic.height / 914400


B = {"bold": True}
O = {"bold": True, "color": ORANGE}


def build():
    rows = paired()
    flips, acc, pool = fig_flips(rows), fig_accuracy(rows), fig_pooling()

    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(36), Inches(24)
    s = prs.slides.add_slide(prs.slide_layouts[6])

    # Title bar
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(3.45))
    bar.fill.solid(); bar.fill.fore_color.rgb = rgb(NAVY); bar.line.fill.background()
    box(s, 1.0, .35, 34, 1.6, [("Does Blur Pooling Help a CIFAR-10 Classifier Trained on Shifted Images?",
                                {"size": 64, "bold": True, "color": "FFFFFF", "after": 0})], name="Title")
    box(s, 1.0, 2.35, 34, .8, [("Haotian Si (team captain), Hongbo Yu and Zifeng Zhou   •   Rice University   •   ELEC/COMP 576, Fall 2026",
                               {"size": 34, "color": "D2DDE1"})], name="Authors")

    # Abstract (full width)
    y = heading(s, 1.0, 3.75, 34, "Abstract")
    box(s, 1.0, y, 34, 2.0, [[
        ("Image classifiers can change their answer when a photo moves by a single pixel. ", {}),
        ("Blur pooling", B), (" smooths a network's internal feature maps before shrinking them. We asked whether "
         "this helps after training on shifted images. On 10,000 test images shifted one pixel with reflected borders, "
         "blur reduced the mean flip rate from ", {}),
        ("15.7% to 10.0%", O), (". All three seeds had fewer flips. Mean clean and shifted accuracy changed by "
         "+0.04 and +0.11 percentage points. The mean flip-rate gap narrowed to 0.03 points at four pixels.", {})]], size=30, name="Summary")

    cw, gap, top = 10.95, .58, 6.75
    xs = [1.0, 1.0 + cw + gap, 1.0 + 2 * (cw + gap)]

    # Column 1: Background
    x = xs[0]; y = heading(s, x, top, cw, "Background & motivation")
    box(s, x, y, cw, 1.3, [[("Problem. ", B), ("A one-pixel move changes which pixel “wins” a pooling window, "
        "so the network can predict a different class for the same object [1, 2].", {})]], size=26)
    y += 1.95
    y += picture(s, HERE / "truck.jpg", x + 1.0, y, w=cw - 2.0) + .05
    box(s, x, y, cw, .5, [("A training truck, moved right 1 pixel, and where its pixels changed (edges).",
                           {"size": 20, "italic": True, "color": GREY})])
    y += .7
    bullets(s, x, y, cw, 6.4, [
        [("Why it matters: ", B), "video frames, re-cropped photos and vibrating cameras produce tiny shifts. "
         "A label that flips is hard to trust."],
        [("What exists: ", B), "Zhang [2] added a fixed blur before subsampling; later work made filters adaptive "
         "[3] or the sampling grid adaptive [4, 5]. These mostly test circular shifts on large networks."],
        [("The gap: ", B), "how much does blur add ", ("after", {"italic": True}),
         " a model has learned from shifted images, when shifts create new border pixels, and at what accuracy cost?"],
        [("Data: ", B), "CIFAR-10 [6], 32×32 colour images in 10 classes: 45,000 train / 5,000 validation / "
         "10,000 test."]], size=24)
    y += 4.9
    box(s, x, y, cw, .6, [("Tried, changed or set aside", {"size": 26, "bold": True, "color": TEAL})])
    bullets(s, x, y + .6, cw, 2.4, [
        "Old Assignment 2 model: 20.4% flips, but chosen on test data, so used only as a pilot.",
        "Removed horizontal flips to isolate translation. Padding preserves the feature-map sizes.",
        "Larger shifts: the benefit fell to about zero at 4 px. We report this negative result."], size=21)
    print("col1 end", y + 3.0)

    # Column 2: Experiment
    x = xs[1]; y = heading(s, x, top, cw, "Experiment & model")
    y += picture(s, pool, x + .1, y, w=cw - .2) + .1
    box(s, x, y, cw, .9, [("Same LeNet (2 conv + 3 dense, 83,126 parameters); only the two pooling layers differ. "
                           "Blur spreads a response over neighbours, so a 1-pixel move changes the output less.",
                           {"size": 21, "italic": True, "color": GREY})])
    y += 1.35
    tbl = s.shapes.add_table(3, 3, Inches(x), Inches(y), Inches(cw), Inches(1.7)).table
    cells = [["Mean 1-pixel flip rate", "No training shifts", "Random shifts ±2 px"],
             ["Standard max pool", "A   28.21%", "B   15.68%"],
             ["Max + fixed blur", "C   15.42%", "D   10.04%"]]
    widths = [4.15, 3.4, 3.4]
    for c, wdt in enumerate(widths): tbl.columns[c].width = Inches(wdt)
    for r in range(3):
        for c in range(3):
            cell = tbl.cell(r, c); cell.text = cells[r][c]
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(NAVY if r == 0 else (LIGHT if c == 0 else "FFFFFF"))
            f = cell.text_frame.paragraphs[0].runs[0].font
            f.name = FONT; f.size = Pt(23); f.bold = r == 0 or (r == 2 and c == 2)
            f.color.rgb = rgb("FFFFFF" if r == 0 else (ORANGE if (r == 2 and c == 2) else BODY))
            cell.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    y += 1.95
    bullets(s, x, y, cw, 3.2, [
        [("Matched design: ", B), "3 seeds × 4 models. Within a seed, all models share initial weights and image "
         "order; B and D see identical shifts. 60 epochs, SGD; checkpoint chosen on clean validation only."],
        [("Test: ", B), "move each test image 1, 2 or 4 px left/right/up/down; fill the gap by reflection or the "
         "training mean. ", ("Flip rate", B), " = share of moved views whose class changes."],
        [("Decision rule (set in advance): ", B), "fewer flips in every seed and ≤1 point mean accuracy loss."],
        [("Checks: ", B), "a second border rule (mean fill) and a 9,000-image subset never seen by the old pilot model."]],
        size=23)
    print("col2 end", y + 3.5)

    # Column 3: Results & conclusion
    x = xs[2]; y = heading(s, x, top, cw, "Results")
    box(s, x, y, cw, .6, [("Blur removes about a third of the remaining flips at 1 pixel",
                           {"size": 26, "bold": True})])
    y += .65
    y += picture(s, flips, x, y, w=cw) + .02
    box(s, x, y, cw, .5, [("Dots: seeds 0–2; bar: mean. Positive = fewer flips with blur (D vs B).",
                           {"size": 19, "italic": True, "color": GREY})])
    y += .5
    box(s, x, y, cw, .6, [("Mean accuracy changed little", {"size": 26, "bold": True})])
    y += .6
    y += picture(s, acc, x, y, w=cw) + .1
    bullets(s, x, y, cw, 2.6, [
        [("One pixel: ", O), "the mean flip rate fell by 5.64 points with reflection (36% relative) "
         "and 5.87 points with mean fill. All three seeds improved under both rules."],
        "Seed 0 lost 0.70 points of clean accuracy; seeds 1–2 gained. Same result on 9,000 images unseen by the pilot."],
        size=21)
    y += 1.85
    y = heading(s, x, y, cw, "Conclusion")
    bullets(s, x, y, cw, 3.0, [
        "Shift training reduced one-pixel flips from 28.21% to 15.68% with standard pooling. Blur reduced them further.",
        "At 4 px, the network's total stride, the gain vanishes: blur suits small jitter, not large re-crops.",
        [("Next, for the report: ", B), "measure feature change inside the network; add TA feedback."]], size=21)
    print("col3 end", y + 2.6)

    # References
    rl = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(21.95), Inches(34), Inches(.03))
    rl.fill.solid(); rl.fill.fore_color.rgb = rgb("D2DDE1"); rl.line.fill.background()
    box(s, 1.0, 22.05, 34, 1.8, [
        [("References  ", {"size": 20, "bold": True, "color": TEAL}),
         ("[1] A. Azulay, Y. Weiss, JMLR 20(184), 2019.  [2] R. Zhang, Making Convolutional Networks Shift-Invariant Again, ICML 2019.  "
          "[3] X. Zou et al., Delving Deeper into Anti-aliasing in ConvNets, BMVC 2020.  [4] A. Chaman, I. Dokmanić, "
          "Truly Shift-Invariant CNNs, CVPR 2021.  [5] S. Saha, T. Gokhale, Translation Invariant Polyphase Sampling, WACV 2025.  "
          "[6] A. Krizhevsky, Learning Multiple Layers of Features from Tiny Images, U. Toronto, 2009.", {"size": 20, "color": GREY})],
        [("Code & results: ", {"size": 20, "bold": True, "color": TEAL}),
         ("github.com/Zifeng-Zhou/BlurPooling-Shift-Invariance", {"size": 20, "color": GREY})]], name="Reference list")

    prs.save(HERE / "poster.pptx")
    print("wrote", HERE / "poster.pptx")


if __name__ == "__main__":
    build()
