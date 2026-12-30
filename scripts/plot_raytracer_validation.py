"""Phase 1 figure: published observations against the ray tracer.

Needs results/raytracer_validation.npz. Writes results/raytracer_validation.png.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from lens_operator.raytracer import blur, lens
from lens_operator.testsets import load
from validate_raytracer import PSF_CENTRE, PUBLISHED_ALPHA_FACTOR

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID, AXIS, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230"
DIVERGING = LinearSegmentedColormap.from_list("d", ["#0f4a96", "#6aabf1", "#efefef", "#f47230", "#8a3208"])
LIMIT = 5


def style(ax, title, xlabel):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_axisbelow(True)


def main() -> None:
    r = np.load(ROOT / "results" / "raytracer_validation.npz")
    data = load()
    order = np.argsort(r["arc_chi2"])
    sigma = np.abs(r["arc_chi2"] - 1) / np.sqrt(2 / r["arc_n"])
    # Fixed rules, so the examples are not hand-picked.
    rows = [("Typical set\n(median arc χ²)", order[len(order) // 2]),
            ("Worst set\n(arc χ² furthest\nfrom 1, in σ)", sigma.argmax()),
            ("Set most changed\nby the 128/127\nfactor", r["plain_arc_chi2"].argmax())]

    fig = plt.figure(figsize=(11, 13.2), facecolor="white")
    top = fig.add_gridspec(3, 4, left=0.15, right=0.90, top=0.905, bottom=0.40, wspace=0.05, hspace=0.12)
    fig.text(0.03, 0.965, "The ray tracer reproduces the published images down to the noise", fontsize=15, color=INK, weight="bold")
    fig.text(0.03, 0.945, "Simulated observations from Zenodo 6555463. Checked on 2,936 sets that were not used to choose any setting.", fontsize=10, color=MUTED)
    for i, (label, j) in enumerate(rows):
        k = int(r["index"][j])
        kappa, source, obs, psf = (data[name][k : k + 1] for name in ("kappa", "source", "observation", "psf"))
        rms = float(data["noise_rms"][k])
        plain, model = (blur(lens(f * kappa, source, data["kappa_fov"], data["source_fov"]), psf, PSF_CENTRE)[0].numpy()
                        for f in (1.0, PUBLISHED_ALPHA_FACTOR))
        obs = obs[0].numpy()
        panels = [("Published observation", obs, None), ("Ray tracer (no noise)", model, None),
                  ("Residual / noise,\nmy consistent grid", (obs - plain) / rms, r["plain_arc_chi2"][j]),
                  ("Residual / noise,\nauthors' 128/127 factor", (obs - model) / rms, r["arc_chi2"][j])]
        for c, (title, image, chi2) in enumerate(panels):
            ax = fig.add_subplot(top[i, c])
            if chi2 is None:
                shown = ax.imshow(image, origin="lower", cmap="gray", vmin=0, vmax=float(obs.max()))
            else:
                residual = ax.imshow(image, origin="lower", cmap=DIVERGING, vmin=-LIMIT, vmax=LIMIT)
                ax.text(4, 118, f"arc χ² = {chi2:.2f}", fontsize=9, color=INK, va="center",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(AXIS)
            if i == 0:
                ax.set_title(title, fontsize=10, color=INK)
            if c == 0:
                ax.text(-0.07, 0.5, f"{label}\nset {k}", transform=ax.transAxes, ha="right", va="center", fontsize=9, color=INK)
    bar = fig.colorbar(residual, cax=fig.add_axes([0.915, 0.40, 0.012, 0.505]), extend="both")
    bar.set_label("Residual, in units of the noise", color=MUTED, fontsize=9)
    bar.ax.tick_params(colors=MUTED, labelsize=8.5)
    bar.outline.set_visible(False)

    bottom = fig.add_gridspec(1, 2, left=0.07, right=0.96, top=0.315, bottom=0.075, wspace=0.28)
    ax = fig.add_subplot(bottom[0])
    chi2, expected = r["chi2"], np.sqrt(2 / 128**2)
    bins = np.arange(0.955, 1.0451, 0.003)
    ax.hist(chi2, bins, color=BLUE, edgecolor="white", linewidth=1, label=f"{len(chi2):,} sets")
    x = np.linspace(0.955, 1.045, 300)
    ax.plot(x, len(chi2) * 0.003 * np.exp(-((x - 1) / expected) ** 2 / 2) / (expected * np.sqrt(2 * np.pi)),
            color=ORANGE, lw=2, label="expected from noise alone")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left", handlelength=1.4)
    style(ax, "Whole-image χ² per pixel", "χ² per pixel")
    ax.set_ylabel("sets", color=MUTED, fontsize=9)

    ax = fig.add_subplot(bottom[1])
    names = ["1 ray per pixel", "4 rays", "16 rays", "Mass spread over\neach pixel vs at\nits centre"]
    for y, name in enumerate(names):
        low, mid, high = 100 * np.percentile(r[f"error_{y}"], [1, 50, 99])
        ax.plot([low, high], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(mid, y, "o", ms=9, color=BLUE, mec="white", mew=2)
        ax.annotate(f"{mid:.2g}%", (mid, y), (0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_yticks(range(4), names)
    ax.set_ylim(3.5, -0.6)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1], ["0.01%", "0.1%", "1%"])
    ax.minorticks_off()
    ax.grid(axis="x", color=GRID, lw=0.8)
    style(ax, "Numerical error of the ray tracer itself", "relative L2 error after blurring (log scale)")
    ax.tick_params(axis="y", labelcolor=INK)
    fig.text(0.96, 0.018, f"Dot: median. Line: 1st to 99th percentile of {len(r['error_0'])} sets. Ray counts are compared with 64 rays per pixel.",
             ha="right", fontsize=8.5, color=MUTED)
    fig.savefig(ROOT / "results" / "raytracer_validation.png", dpi=150)


if __name__ == "__main__":
    main()
