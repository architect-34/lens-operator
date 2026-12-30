"""Check the saved training images: accuracy, leaks between sets, and a contact sheet.

Writes results/training_images_check.json and results/training_images.png.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lens_operator.psf import gaussian_psf
from lens_operator.raytracer import blur, lens
from lens_operator.testsets import load

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED = "#191919", "#666666"
PARTS = {"train": "Training", "val": "Validation", "large": "Held-out large\nlenses"}


def main() -> None:
    split = np.load(ROOT / "results" / "split.npz")
    radius = np.load(ROOT / "data" / "einstein_radius_train.npy")
    kappa, sources = (np.load(ROOT / "data" / f"{n}_train.npy", mmap_mode="r") for n in ("kappa", "sources"))
    pairs = {p: np.load(ROOT / "data" / f"pairs_{p}.npz") for p in PARTS}
    images = {p: np.load(ROOT / "data" / f"images_{p}.npy", mmap_mode="r") for p in PARTS}
    test = load()
    fov, source_fov = test["kappa_fov"], test["source_fov"]
    rng = np.random.default_rng(0)
    psf = gaussian_psf(0.1, fov / 128, 21, torch.float64)
    report = {}
    for p in PARTS:
        pick = np.sort(rng.choice(len(images[p]), 32, replace=False))
        a, b = (torch.from_numpy(np.stack([m[j] for j in pairs[p][k][pick]])).double()
                for m, k in ((kappa, "kappa"), (sources, "source")))
        exact = blur(lens(a, b, fov, source_fov, supersample=8), psf.expand(32, -1, -1), 10).numpy()
        saved = np.stack([images[p][j] for j in pick])
        error = np.linalg.norm((saved - exact).reshape(32, -1), axis=1) / np.linalg.norm(exact.reshape(32, -1), axis=1)
        r = radius[pairs[p]["kappa"]]
        report[p] = {"images": len(images[p]), "relative_l2_vs_64_rays_float64_cpu": {"median": float(np.median(error)), "max": float(error.max())},
                     "einstein_radius_min_median_max": [float(v) for v in np.percentile(r, [0, 50, 100])],
                     "images_with_radius_below_0.25": int((r < 0.25).sum()), "images_with_radius_below_0.5": int((r < 0.5).sum())}
    group = lambda p, k: set(split[{"kappa": "kappa_group", "source": "sources_group"}[k]][pairs[p][k]].tolist())
    report["shared_groups"] = {
        "train and val, mass": len(group("train", "kappa") & group("val", "kappa")),
        "train and val, galaxies": len(group("train", "source") & group("val", "source")),
        "train and large, galaxies": len(group("train", "source") & group("large", "source")),
        "train and large, mass (same halo, rescaled)": len(group("train", "kappa") & group("large", "kappa"))}
    (ROOT / "results" / "training_images_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    fig, axes = plt.subplots(4, 8, figsize=(12, 7.0), facecolor="white")
    fig.subplots_adjust(left=0.11, right=0.99, top=0.86, bottom=0.02, wspace=0.05, hspace=0.18)
    fig.text(0.02, 0.955, "Clean training images, drawn at random", fontsize=14, weight="bold", color=INK)
    fig.text(0.02, 0.918, "Simulated: TNG100 mass maps with processed Hubble galaxies. Each image is scaled to its own peak. Labels: Einstein radius in arcsec.", fontsize=9.5, color=MUTED)
    rows = []
    for p, name in PARTS.items():
        pick = rng.choice(len(images[p]), 8, replace=False)
        rows.append((name, [images[p][j] for j in pick], radius[pairs[p]["kappa"][pick]]))
    rk = np.concatenate([pairs[p]["rejected_kappa"] for p in PARTS])
    rs = np.concatenate([pairs[p]["rejected_source"] for p in PARTS])
    pick = rng.choice(len(rk), 8, replace=False)
    a, b = (torch.from_numpy(np.stack([m[j] for j in i[pick]])) for m, i in ((kappa, rk), (sources, rs)))
    rejected = blur(lens(a, b, fov, source_fov, supersample=4), psf.float().expand(8, -1, -1), 10).numpy()
    rows.append(("Rejected\n(cut by edge)", rejected, radius[rk[pick]]))
    for line, (name, row, r) in zip(axes, rows):
        for ax, image, value in zip(line, row, r):
            ax.imshow(image, origin="lower", cmap="gray", vmin=0, vmax=image.max())
            ax.set_title(f"{value:.2f}", fontsize=8.5, color=MUTED, pad=2)
            ax.set_xticks([]), ax.set_yticks([])
        line[0].text(-0.1, 0.5, name, transform=line[0].transAxes, ha="right", va="center", fontsize=9.5, color=INK)
    fig.savefig(ROOT / "results" / "training_images.png", dpi=130)


if __name__ == "__main__":
    main()
