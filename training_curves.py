"""Reproduce the paired clean-validation curves from the archived B/D runs."""

import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
STAGES = ((1, 25, 0.02), (26, 40, 0.004), (41, 60, 0.0008))
SEEDS = (0, 1, 2)


def paired_curve(seed, validation_size):
    histories = []
    epochs = list(range(1, STAGES[-1][1] + 1))
    for condition in ("B", "D"):
        path = RESULTS / "runs" / f"{condition}{seed}" / "history.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if [int(row["epoch"]) for row in rows] != epochs:
            raise ValueError(f"{path}: expected epochs 1 through {epochs[-1]} in order")
        histories.append(rows)

    standard, blur = histories
    differences = []
    for first, last, rate in STAGES:
        for epoch in range(first, last + 1):
            b, d = standard[epoch - 1], blur[epoch - 1]
            for field in ("order_hash", "offset_hash"):
                if not b[field] or b[field] != d[field]:
                    raise ValueError(f"Seed {seed}, epoch {epoch}: unmatched {field}")
            for row in (b, d):
                if not isclose(float(row["lr"]), rate):
                    raise ValueError(f"Seed {seed}, epoch {epoch}: expected learning rate {rate}")
                accuracy = int(row["val_correct"]) / validation_size
                if not 0 <= accuracy <= 1 or not isclose(accuracy, float(row["val_accuracy"])):
                    raise ValueError(f"Seed {seed}, epoch {epoch}: inconsistent validation count")
            differences.append(100 * (int(d["val_correct"]) - int(b["val_correct"])) / validation_size)
    return differences


def write_summary(curves):
    path = RESULTS / "training_stages.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["first_epoch", "last_epoch", "learning_rate",
                         *(f"seed_{seed}_pp" for seed in SEEDS), "mean_pp"])
        for first, last, rate in STAGES:
            seed_means = [mean(curves[seed][first - 1:last]) for seed in SEEDS]
            writer.writerow([first, last, rate, *(f"{v:.6f}" for v in [*seed_means, mean(seed_means)])])


def draw_curves(curves):
    epochs = range(1, STAGES[-1][1] + 1)
    fig, ax = plt.subplots(figsize=(3.5, 2.0), layout="constrained")
    ax.axhline(0, color="0.55", linewidth=0.6)
    for _, last, _ in STAGES[:-1]:
        ax.axvline(last + 0.5, color="0.55", linewidth=0.7, linestyle=":")
    colors = ("#3878a0", "#bd633f", "#47967b")
    styles = ("-", "--", "-.")
    for seed, color, style in zip(SEEDS, colors, styles):
        ax.plot(epochs, curves[seed], label=f"Seed {seed}", color=color, linestyle=style, linewidth=0.8)
    ax.plot(epochs, [mean(values) for values in zip(*curves.values())],
            label="Mean", color="#182733", linewidth=1.7)
    ax.set(xlim=(1, 60), xticks=(1, 10, 20, 30, 40, 50, 60),
           xlabel="Training epoch", ylabel="D − B accuracy (pp)")
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=4, frameon=False,
              fontsize=7, columnspacing=0.9, handlelength=1.6)
    fig.savefig(ROOT / "report/figures/training_curves.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    validation_size = json.loads((RESULTS / "split.json").read_text(encoding="utf-8"))["val_count"]
    curves = {seed: paired_curve(seed, validation_size) for seed in SEEDS}
    draw_curves(curves)
    write_summary(curves)
