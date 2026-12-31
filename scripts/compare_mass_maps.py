"""How do the published test mass maps differ from the training file's maps of the same size?

Exploratory: written after seeing that test errors are higher at equal Einstein
radius. Writes results/mass_map_comparison.json.
"""

import json

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from evaluate_test import ROOT
from lens_operator.einstein import einstein_radius
from lens_operator.inputs import KAPPA_FOV, load_pairs
from lens_operator.raytracer import pixel_grid
from lens_operator.testsets import load

SCALE = KAPPA_FOV / 128


def properties(kappa: torch.Tensor) -> dict[str, np.ndarray]:
    out = []
    x, y = pixel_grid(128, KAPPA_FOV, device="cuda")
    for k in kappa.split(128):
        k = k.cuda()
        b, peak = len(k), k.flatten(1).argmax(1)
        px, py = x.flatten()[peak][:, None, None], y.flatten()[peak][:, None, None]
        r = ((x - px) ** 2 + (y - py) ** 2).sqrt()
        radius = einstein_radius(k, SCALE)
        # Clumps: local maxima over 9 x 9 pixels, at least 3 times the median of the ring they sit in.
        ring = (r / 0.12).long().clamp(max=39)
        flat, order = ring.flatten(1), None
        median = torch.stack([torch.where(ring == i, k, torch.nan).flatten(1).nanmedian(1).values for i in range(40)], 1)
        smooth = median.gather(1, flat).view_as(k)
        clump = (k == F.max_pool2d(k[:, None], 9, 1, 4)[:, 0]) & (k > 3 * smooth) & (r > 0.5)
        excess = ((k - smooth).clamp(min=0) * (r > 0.5)).sum((1, 2)) * SCALE**2
        # Shape of the mass within 2 arcsec of the peak.
        w = k * (r < 2)
        w = w / w.sum((1, 2), keepdim=True)
        dx, dy = x - px, y - py
        xx, yy, xy = (w * dx**2).sum((1, 2)), (w * dy**2).sum((1, 2)), (w * dx * dy).sum((1, 2))
        inside = lambda a: (k * (r < a)).sum((1, 2)) / (r < a).sum((1, 2))
        out.append(torch.stack([radius, (px**2 + py**2).sqrt().view(b), clump.sum((1, 2)).float(), excess, ((xx - yy) ** 2 + 4 * xy**2).sqrt() / (xx + yy),
                                k.amax((1, 2)), torch.log(inside(0.3) / inside(1.5)) / np.log(1.5 / 0.3), torch.cat([k[:, 0], k[:, -1], k[:, :, 0], k[:, :, -1]], 1).median(1).values], 1).cpu())
    names = ["einstein_radius", "peak_offset_arcsec", "clumps", "lumpy_mass", "elongation", "peak_kappa", "steepness", "edge_kappa"]
    return dict(zip(names, torch.cat(out).numpy().T))


@torch.no_grad()
def main() -> None:
    maps = {"validation": load_pairs("val", 2000)["kappa"], "large_rings": load_pairs("large")["kappa"], "test": load()["kappa"]}
    p = {k: properties(v) for k, v in maps.items()}
    error = np.load(ROOT / "results" / "test_metrics.npz")["unet_l2"].mean(0)
    other = {"1.5-2.2": "validation", "2.2-3.0": "large_rings"}
    report = {"medians_at_equal_radius": {}, "spearman_with_unet_test_error": {}}
    for label, name in other.items():
        low, high = map(float, label.split("-"))
        rows = report["medians_at_equal_radius"][label] = {}
        for k in (name, "test"):
            q = p[k]
            pick = (q["einstein_radius"] >= low) & (q["einstein_radius"] < high)
            rows[k] = {"maps": int(pick.sum()), **{n: float(np.median(v[pick])) for n, v in q.items()}, "mean_clumps": float(q["clumps"][pick].mean())}
            print(label, k, {n: round(v, 3) for n, v in rows[k].items()})
        t = p["test"]
        pick = (t["einstein_radius"] >= low) & (t["einstein_radius"] < high)
        row = report["spearman_with_unet_test_error"][label] = {n: float(spearmanr(v[pick], error[pick])[0]) for n, v in t.items()}
        print("   correlation with error", {n: round(v, 2) for n, v in row.items()})
    (ROOT / "results" / "mass_map_comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
