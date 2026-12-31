"""Figure: a typical and a bad test image, and where the errors are.

Needs results/test_metrics.npz and .json. Writes results/test_results.png.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate_test import clean_images, load_model
from lens_operator.testsets import load
from lens_operator.train import predict
from plot_raytracer_validation import AXIS, BLUE, DIVERGING, GRID, INK, MUTED, ORANGE, style

ROOT = Path(__file__).resolve().parents[1]
COLOURS = {"unet": BLUE, "fno": ORANGE}
NAMES = {"unet": "U-Net", "fno": "FNO"}


@torch.no_grad()
def main() -> None:
    report = json.loads((ROOT / "results" / "test_metrics.json").read_text())
    r, data = np.load(ROOT / "results" / "test_metrics.npz"), load()
    # Fixed rule, so examples are not hand-picked: rank by the error averaged over both models and all seeds.
    order = np.argsort((r["unet_l2"].mean(0) + r["fno_l2"].mean(0)) / 2)
    rows = [("Typical image\n(median error)", order[len(order) // 2]), ("Bad image\n(99th percentile)", order[int(0.99 * len(order))])]
    pick = torch.tensor([int(j) for _, j in rows])
    pairs = {k: data[k][pick] for k in ("kappa", "source")}
    truth = clean_images(pairs["kappa"], pairs["source"], data["kappa_fov"], data["source_fov"])
    guesses = {}
    for name in NAMES:
        model, config = load_model(name, report["epochs"], report["seeds"][0])
        guesses[name] = predict(model, pairs, config).cpu()

    u, f = report["unet"], report["fno"]
    fig = plt.figure(figsize=(11, 8.6), facecolor="white")
    fig.text(0.03, 0.965, "Both networks blur fine detail and struggle with the largest lenses", fontsize=15, color=INK, weight="bold")
    fig.text(0.03, 0.942, f"3,000 test pairs (simulated masses, processed Hubble galaxies), clean ray-traced truth. Average of {len(report['seeds'])} seeds; examples use seed {report['seeds'][0]}.", fontsize=10, color=MUTED)
    top = fig.add_gridspec(2, 5, left=0.14, right=0.92, top=0.885, bottom=0.42, wspace=0.05, hspace=0.06)
    for i, (label, j) in enumerate(rows):
        t = truth[i].numpy()
        panels = [("Exact image", t, None)] + [(NAMES[n], guesses[n][i].numpy(), n) for n in NAMES]
        for c, (title, image, name) in enumerate(panels):
            ax = fig.add_subplot(top[i, c])
            light = ax.imshow(image, cmap="gray", vmin=0, vmax=t.max(), origin="lower")
            if name:
                error = np.linalg.norm(image - t) / np.linalg.norm(t)
                ax.text(4, 118, f"error {100 * error:.0f}%", fontsize=9, color="white")
                bx = fig.add_subplot(top[i, c + 2])
                diff = bx.imshow((image - t) / t.max(), cmap=DIVERGING, vmin=-0.3, vmax=0.3, origin="lower")
                bx.set_xticks([]), bx.set_yticks([])
                [s.set_visible(False) for s in bx.spines.values()]
                if i == 0:
                    bx.set_title(f"{title} minus exact", fontsize=9.5, color=INK)
            else:
                ax.text(-0.08, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=9.5, color=INK)
            ax.set_xticks([]), ax.set_yticks([])
            [s.set_visible(False) for s in ax.spines.values()]
            if i == 0:
                ax.set_title(title, fontsize=9.5, color=INK)
    bar = fig.colorbar(diff, cax=fig.add_axes([0.935, 0.50, 0.011, 0.30]), ticks=[-0.3, 0, 0.3])
    bar.ax.set_yticklabels(["−30%", "0", "+30%"], fontsize=8.5, color=MUTED)
    bar.ax.set_title("of peak", fontsize=8.5, color=MUTED, pad=6, loc="left")
    bar.outline.set_visible(False), bar.ax.tick_params(length=0)

    bottom = fig.add_gridspec(1, 3, left=0.07, right=0.975, top=0.33, bottom=0.085, wspace=0.28)
    ax = fig.add_subplot(bottom[0])
    centres = np.arange(8) + 0.5
    for n in NAMES:
        ax.plot(centres, 100 * np.array(report[n]["frequency_median"]), color=COLOURS[n], lw=2, marker="o", ms=6, mec="white", mew=1.2, label=NAMES[n])
    ax.set_ylim(0, 160), ax.grid(axis="y", color=GRID, lw=0.8)
    style(ax, "Median error by level of detail (%)", "Spatial frequency (cycles per arcsec): coarse → fine")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")

    def bars(ax, labels, values, title, xlabel):
        for k, n in enumerate(NAMES):
            x = np.arange(len(labels)) + (k - 0.5) * 0.38
            b = ax.bar(x, [100 * m for m, _ in values[n]], 0.35, color=COLOURS[n])
            ax.errorbar(x, [100 * m for m, _ in values[n]], yerr=[100 * s for _, s in values[n]], fmt="none", ecolor=INK, elinewidth=1)
        ax.set_xticks(range(len(labels)), labels), ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_ylim(0, 48)
        style(ax, title, xlabel)

    edges = list(u["l2_by_einstein_radius"])
    labels = ["< 1.0", "1.0–1.5", "1.5–2.2", "> 2.2"]
    bars(fig.add_subplot(bottom[1]), labels, {n: [(report[n]["l2_by_einstein_radius"][e]["mean"], report[n]["l2_by_einstein_radius"][e]["sd_between_seeds"]) for e in edges] for n in NAMES},
         "Mean error by lens size (%)", "Einstein radius (arcsec); > 2.2 is rare in training")
    parts = ["thick", "thin"]
    bars(fig.add_subplot(bottom[2]), ["Thick arcs", "Thin arcs"], {n: [(report[n][p]["mean"], report[n][p]["sd_between_seeds"]) for p in parts] for n in NAMES},
         "Mean error by arc width (%)", "Bars: ± spread between seeds")
    fig.savefig(ROOT / "results" / "test_results.png", dpi=150)
    print([int(j) for _, j in rows])


if __name__ == "__main__":
    main()
