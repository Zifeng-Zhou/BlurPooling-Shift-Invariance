"""Draw report/figures/pooling.{pdf,png}: a 1-D toy example of why blur pooling
reacts more smoothly to a one-pixel shift. Uses NumPy only (no trained weights),
mirroring the 2-D operations in model.py: MaxPool2d(2,2) versus MaxBlurPool
(dense 2-max at stride 1, one-sample edge-exclusive reflection, [1,2,1]/4 blur,
keep even positions)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

FIG = Path("report/figures")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#203342", "text.color": "#203342", "pdf.fonttype": 42})


def maxpool(x):
    return x.reshape(-1, 2).max(1)


def maxblurpool(x):
    a = np.maximum(x[:-1], x[1:])                  # dense 2-max, stride 1
    a = np.concatenate([a[1:2], a, a[-2:-1]])      # reflect one sample
    b = np.convolve(a, [.25, .5, .25], "valid")    # fixed binomial blur
    return b[::2]                                  # keep even positions


def main():
    x = np.zeros(16); x[7] = 1                     # one strong activation (an edge)
    s = np.zeros(16); s[8] = 1                     # same activation, one sample right
    rows = [("Input: one strong activation", x, s),
            ("Standard max pool\n(2-max, stride 2)", maxpool(x), maxpool(s)),
            ("MaxBlurPool\n(2-max, blur, stride 2)", maxblurpool(x), maxblurpool(s))]
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 2.2), sharey=True)
    for ax, (label, a, b) in zip(axes, rows):
        n = np.arange(len(a))
        ax.bar(n - .2, a, .38, color="#34475a", label="Original")
        ax.bar(n + .2, b, .38, color="#ce592f", label="Shifted 1 px")
        title = label.replace("\n", " ")
        if a is not x:
            title += f"   total change {np.abs(a - b).sum():.1f}"
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.set_xticks([]); ax.set_yticks([0, 1]); ax.set_ylim(0, 1.2)
    axes[0].legend(frameon=False, fontsize=7, ncol=1, loc="upper left")
    fig.tight_layout(h_pad=.6)
    FIG.mkdir(parents=True, exist_ok=True)
    for typ in ("pdf", "png"):
        fig.savefig(FIG / f"pooling.{typ}", dpi=180, bbox_inches="tight", pad_inches=.04)
    print("standard", maxpool(x), maxpool(s))
    print("blur", maxblurpool(x).round(3), maxblurpool(s).round(3))


if __name__ == "__main__":
    main()
