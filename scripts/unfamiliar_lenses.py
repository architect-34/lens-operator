"""Score the networks on lenses unlike the training set. Design: docs/metrics.md.

    python scripts/unfamiliar_lenses.py EPOCHS SEED [SEED ...]

Writes results/unfamiliar_lenses.json and .npz.
"""

import json
import sys

import numpy as np
import torch

from evaluate_test import CONFIG as METRICS, IMAGES, ROOT, clean_images, load_model, score, summary
from lens_operator.einstein import einstein_radius
from lens_operator.inputs import KAPPA_FOV, SOURCE_FOV, load_pairs
from lens_operator.profiles import elliptical_isothermal
from lens_operator.train import predict

CONFIG = json.loads((ROOT / "configs" / "unfamiliar_lenses.json").read_text())


def analytic(rng: np.random.Generator) -> tuple[dict, dict]:
    count = CONFIG["analytic_lenses"]
    shape = {"radius": rng.uniform(*CONFIG["einstein_radius_range_arcsec"], count), "axis_ratio": rng.uniform(*CONFIG["axis_ratio_range"], count),
             "angle": rng.uniform(0, np.pi, count)}
    v = [torch.from_numpy(a).cuda() for a in shape.values()]
    kappa = torch.cat([elliptical_isothermal(*(a[i : i + 64] for a in v), 128, KAPPA_FOV, CONFIG["subpixels"], CONFIG["core_arcsec"]).float().cpu()
                       for i in range(0, count, 64)])
    galaxies = np.load(ROOT / "data" / "sources_train.npy", mmap_mode="r")
    pick = rng.choice(np.load(ROOT / "results" / "split.npz")["sources_val"], count, replace=False)
    source = torch.from_numpy(np.stack([galaxies[i] for i in pick]))
    return {"kappa": kappa, "source": source, "image": clean_images(kappa, source, KAPPA_FOV, SOURCE_FOV)}, shape


def allowed(image: torch.Tensor) -> np.ndarray:
    """The rules that decided which training images were kept."""
    border, peak = IMAGES["edge_border_pixels"], image.amax((1, 2))
    inner = image.clone()
    inner[:, border:-border, border:-border] = 0
    return ((peak >= IMAGES["min_peak_brightness"]) & (inner.amax((1, 2)) <= IMAGES["max_edge_to_peak"] * peak)).numpy()


@torch.no_grad()
def main() -> None:
    epochs, seeds = int(sys.argv[1]), [int(s) for s in sys.argv[2:]]
    split = np.load(ROOT / "results" / "split.npz")
    lenses, shape = analytic(np.random.default_rng(CONFIG["seed"]))
    sets = {"validation": load_pairs("val", CONFIG["validation_pairs"]), "large_rings": load_pairs("large"), "analytic": lenses}
    halo = {"large_rings": split["kappa_group"][np.load(ROOT / "data" / "pairs_large.npz")["kappa"]], "analytic": np.arange(len(lenses["image"]))}
    order = np.sort(np.random.default_rng(0).permutation(len(np.load(ROOT / "data" / "pairs_val.npz")["kappa"]))[: CONFIG["validation_pairs"]])
    halo["validation"] = split["kappa_group"][np.load(ROOT / "data" / "pairs_val.npz")["kappa"][order]]
    keep = {k: allowed(v["image"]) for k, v in sets.items()}
    radius = {k: torch.cat([einstein_radius(b.cuda(), KAPPA_FOV / 128).cpu() for b in v["kappa"].split(64)]).numpy() for k, v in sets.items()}
    # load_pairs("large") sorts by row, so it matches the order of pairs_large.npz.
    known = np.isin(halo["large_rings"], split["kappa_group"][split["kappa_train"]])
    edges, ratios = METRICS["einstein_radius_edges_arcsec"], CONFIG["axis_ratio_edges"]
    parts = {k: {"all": keep[k], **{f"radius {a}-{b}": keep[k] & (radius[k] >= a) & (radius[k] < b) for a, b in zip(edges, edges[1:])}} for k in sets}
    parts["large_rings"] |= {"halo also in training, smaller": keep["large_rings"] & known, "halo not in training": keep["large_rings"] & ~known}
    parts["analytic"] |= {f"axis ratio {a}-{b}, radius < 2.2": keep["analytic"] & (radius["analytic"] < 2.2) & (shape["axis_ratio"] >= a) & (shape["axis_ratio"] < b)
                          for a, b in zip(ratios, ratios[1:])}
    report = {"epochs": epochs, "seeds": seeds, "config": CONFIG, "sets": {k: {"pairs": len(v["image"]), "rejected_by_training_rules": int((~keep[k]).sum()),
              "kappa_peak_median": float(v["kappa"].amax((1, 2)).median())} for k, v in sets.items()}}
    raw = {}
    for name in ("unet", "fno"):
        runs = [load_model(name, epochs, s) for s in seeds]
        for k, pairs in sets.items():
            scores = [score(lambda s: predict(model, pairs, config, s), pairs["image"], KAPPA_FOV) for model, config in runs]
            m = {q: np.stack([s[q] for s in scores]) for q in ("l2", "arc", "flux")}
            raw |= {f"{k}_{name}_{q}": v.astype(np.float32) for q, v in m.items()}
            report["sets"][k][name] = {p: {q: summary(v[:, chosen], halo[k][chosen]) for q, v in m.items()} for p, chosen in parts[k].items() if chosen.sum() >= 20}
    np.savez_compressed(ROOT / "results" / "unfamiliar_lenses.npz", **raw, **{f"analytic_{k}": v for k, v in shape.items()},
                        **{f"{k}_measured_radius": v for k, v in radius.items()}, **{f"{k}_kept": v for k, v in keep.items()})
    (ROOT / "results" / "unfamiliar_lenses.json").write_text(json.dumps(report, indent=2) + "\n")
    for k, row in report["sets"].items():
        print(k, {q: v for q, v in row.items() if q not in ("unet", "fno")})
        for p in row["unet"]:
            print(f"  {p:34s}", " | ".join(f"{n} n={row[n][p]['l2']['images']} mean {row[n][p]['l2']['mean']:.4f} {np.round(row[n][p]['l2']['mean_per_seed'], 3)} ci {np.round(row[n][p]['l2']['mean_ci95_over_halos'], 3)}"
                                           f" med {row[n][p]['l2']['median']:.3f} p99 {row[n][p]['l2']['p99']:.3f} arc {row[n][p]['arc']['mean']:.3f} flux {row[n][p]['flux']['mean']:+.3f}" for n in ("unet", "fno")))


if __name__ == "__main__":
    main()
