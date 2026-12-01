"""Optional follow-up promised in the proposal: look inside the trained networks.

Uses the validation-selected checkpoints in artifacts/runs/{B,D}{seed}/best.pt
(kept locally, not in git) and the official test archive. Produces

  results/feature_stability.csv   relative change of the features each network passes
                                  to its dense classifier (after pool2) under 1/2/4-pixel
                                  reflected shifts, for B and D at every seed
  report/figures/features.{pdf,png}
                                  first-layer filters of B and D (seed 0) and the
                                  first-pooling feature maps for test IDs 108 and 22
                                  (the Fig. 5 examples), clean versus one pixel right

Run from the repository root:   python visualize_features.py   (GPU optional, CPU ~1 min)
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import archive_batches
from model import LeNet, shift
from train import FORMAL

DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
FIG = Path("report/figures")
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "text.color": "#203342"})


def load(condition, seed, device):
    net = LeNet(condition in "CD").to(device).eval()
    state = torch.load(FORMAL / f"{condition}{seed}" / "best.pt", map_location=device, weights_only=True)
    net.load_state_dict(state["model"])
    return net


def stages(net, x):
    """Return the post-pool1 map and the flattened post-pool2 features."""
    p1 = net.pool1(net.conv1(x).tanh())
    p2 = net.pool2(net.conv2(p1).tanh())
    return p1, p2.flatten(1)


@torch.inference_mode()
def feature_change(net, x, magnitude):
    """Mean over images and four directions of ||f(shifted) - f(clean)|| / ||f(clean)||."""
    total, count = 0.0, 0
    for batch in x.split(500):
        _, clean = stages(net, batch)
        norm = clean.norm(dim=1).clamp_min(1e-8)
        for dx, dy in DIRECTIONS:
            _, moved = stages(net, shift(batch, dx * magnitude, dy * magnitude, "reflect"))
            total += ((moved - clean).norm(dim=1) / norm).sum().item()
            count += len(batch)
    return total / count


def show_filters(ax_row, net, label):
    w = net.conv1.weight.detach().cpu().numpy()          # 6 x 3 x 5 x 5
    for k, ax in enumerate(ax_row):
        f = w[k].transpose(1, 2, 0)
        f = (f - f.min()) / (f.max() - f.min() + 1e-8)
        ax.imshow(f, interpolation="nearest"); ax.axis("off")
    ax_row[0].set_title(label, fontsize=8, loc="left")


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = json.loads(Path("results/split.json").read_text())
    raw, y = archive_batches(["test_batch"])
    mean = torch.tensor(info["mean"], device=device)[None, :, None, None]
    std = torch.tensor(info["std"], device=device)[None, :, None, None]
    x = (torch.from_numpy(raw).to(device).float() / 255 - mean) / std

    rows = []
    for seed in range(3):
        for c in "BD":
            net = load(c, seed, device)
            for m in (1, 2, 4):
                rows.append(dict(seed=seed, condition=c, pixels=m,
                                 relative_feature_change=round(feature_change(net, x, m), 6)))
                print(rows[-1])
    Path("results").mkdir(exist_ok=True)
    with open("results/feature_stability.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for m in (1, 2, 4):
        b = np.mean([r["relative_feature_change"] for r in rows if r["condition"] == "B" and r["pixels"] == m])
        d = np.mean([r["relative_feature_change"] for r in rows if r["condition"] == "D" and r["pixels"] == m])
        print(f"{m} px: B {b:.4f}  D {d:.4f}  D/B {d / b:.3f}")

    # Figure: filters (seed 0) and pool1 maps for the two Fig. 5 examples.
    nets = {c: load(c, 0, device) for c in "BD"}
    ids = [e["id"] for e in json.loads(Path("results/examples.json").read_text())]
    fig = plt.figure(figsize=(7.0, 4.2))
    grid = fig.add_gridspec(2 + 2 * len(ids), 7, hspace=.45, wspace=.08)
    for r, c in enumerate("BD"):
        label = fig.add_subplot(grid[r, 0]); label.axis("off")
        label.text(0, .5, f"{c}: conv1\nfilters", fontsize=7, va="center")
        show_filters([fig.add_subplot(grid[r, k + 1]) for k in range(6)], nets[c], "")
    for i, idx in enumerate(ids):
        img = x[idx:idx + 1]
        moved = shift(img, 1, 0, "reflect")
        for r, c in enumerate("BD"):
            a, _ = stages(nets[c], img)
            b, _ = stages(nets[c], moved)
            diff = (b - a).abs()[0].cpu().numpy()          # 6 x 16 x 16
            row = 2 + 2 * i + r
            ax = fig.add_subplot(grid[row, 0])
            ax.imshow((raw[idx].transpose(1, 2, 0)), interpolation="nearest"); ax.axis("off")
            ax.set_title(f"ID {idx}, {c}", fontsize=7, loc="left")
            for k in range(6):
                ax = fig.add_subplot(grid[row, k + 1])
                ax.imshow(diff[k], cmap="magma", vmin=0, vmax=1, interpolation="nearest"); ax.axis("off")
                if row == 2:
                    ax.set_title(f"|change| ch {k}", fontsize=7)
    FIG.mkdir(parents=True, exist_ok=True)
    for typ in ("pdf", "png"):
        fig.savefig(FIG / f"features.{typ}", dpi=180, bbox_inches="tight", pad_inches=.04)
    print("wrote report/figures/features.{pdf,png} and results/feature_stability.csv")


if __name__ == "__main__":
    main()
