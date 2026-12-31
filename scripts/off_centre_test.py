"""Does moving a lens off the centre of the map raise the networks' errors?

    python scripts/off_centre_test.py EPOCHS SEED [SEED ...]

Written after seeing that the published test lenses sit further off-centre
than the training ones. Two parts:
1. Test-set error against how far the mass peak is from the centre.
2. A controlled test: the same 500 analytic lenses and galaxies, moved as a
   whole. Then the exact image only shifts, so any rise in error comes from
   the networks. The lens is also moved alone.
Writes results/off_centre.json.
"""

import json
import sys

import numpy as np
import torch

from compare_mass_maps import properties
from evaluate_test import CONFIG as METRICS, ROOT, clean_images, load_model
from lens_operator.inputs import KAPPA_FOV, SOURCE_FOV, load_pairs
from lens_operator.metrics import halo_interval
from lens_operator.profiles import elliptical_isothermal
from lens_operator.raytracer import pixel_grid, sample
from lens_operator.testsets import load
from lens_operator.train import evaluate

COUNT, SHIFTS = 500, (0.0, 0.25, 0.5, 0.75)


@torch.no_grad()
def main() -> None:
    epochs, seeds = int(sys.argv[1]), [int(s) for s in sys.argv[2:]]
    models = {n: [load_model(n, epochs, s) for s in seeds] for n in ("unet", "fno")}
    report = {"epochs": epochs, "seeds": seeds, "peak_offset_percentiles_1_16_50_84_99": {}, "test_error_by_offset": {}, "moved_analytic_lenses": {}}

    train = np.load(ROOT / "data" / "kappa_train.npy", mmap_mode="r")
    rows = np.sort(np.random.default_rng(0).choice(np.load(ROOT / "data" / "pairs_train.npz")["kappa"], 3000, replace=False))
    offsets = {"training": properties(torch.from_numpy(np.stack([train[i] for i in rows]))), "test": properties(load()["kappa"])}
    for k, v in offsets.items():
        report["peak_offset_percentiles_1_16_50_84_99"][k] = np.percentile(v["peak_offset_arcsec"], [1, 16, 50, 84, 99]).tolist()
    print(report["peak_offset_percentiles_1_16_50_84_99"])
    saved, t = np.load(ROOT / "results" / "test_metrics.npz"), offsets["test"]
    for low, high in ((1.0, 1.5), (1.5, 2.2), (2.2, 3.0)):
        for a, b in ((0, 0.4), (0.4, 0.8), (0.8, 5)):
            pick = (t["einstein_radius"] >= low) & (t["einstein_radius"] < high) & (t["peak_offset_arcsec"] >= a) & (t["peak_offset_arcsec"] < b)
            row = report["test_error_by_offset"][f"radius {low}-{high}, offset {a}-{b}"] = {
                "images": int(pick.sum()), "halos": len(np.unique(saved["halo_group"][pick])), **{n: float(saved[f"{n}_l2"][:, pick].mean()) for n in models}}
            print(f"radius {low}-{high} offset {a}-{b}", row)

    rng = np.random.default_rng(1)
    draw = lambda low, high: torch.from_numpy(rng.uniform(low, high, COUNT)).cuda()
    shape, way = (draw(1.0, 2.2), draw(0.5, 1.0), draw(0, np.pi)), draw(0, 2 * np.pi)
    source = load_pairs("val", COUNT, seed=1)["source"]
    x, y = pixel_grid(128, SOURCE_FOV)
    for d in SHIFTS:
        cx, cy = d * way.cos(), d * way.sin()
        kappa = torch.cat([elliptical_isothermal(*(v[i : i + 64] for v in shape), 128, KAPPA_FOV, centre=(cx[i : i + 64], cy[i : i + 64])).float().cpu()
                           for i in range(0, COUNT, 64)])
        sx, sy = (c.float().cpu()[:, None, None] for c in (cx, cy))
        moved = sample(source, x - sx, y - sy, SOURCE_FOV)
        for label, s in (("lens and galaxy moved", moved), ("lens moved alone", source)):
            if d == 0 and label != "lens and galaxy moved":
                continue
            image = clean_images(kappa, s, KAPPA_FOV, SOURCE_FOV)
            row = report["moved_analytic_lenses"][f"{label} {d}"] = {"galaxy_light_kept": float((s.sum((1, 2)) / source.sum((1, 2))).median())}
            for n, runs in models.items():
                e = np.stack([evaluate(m, {"kappa": kappa, "source": s, "image": image}, c).numpy() for m, c in runs])
                row[n] = {"mean": float(e.mean()), "mean_per_seed": e.mean(1).tolist(), "ci95_over_lenses": halo_interval(e.mean(0), np.arange(COUNT), METRICS["bootstrap_draws"])}
            print(f"{label} {d}", round(row["galaxy_light_kept"], 3), {n: (round(row[n]["mean"], 4), np.round(row[n]["mean_per_seed"], 3).tolist(), np.round(row[n]["ci95_over_lenses"], 3).tolist()) for n in models}, flush=True)
    (ROOT / "results" / "off_centre.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
