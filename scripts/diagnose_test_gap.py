"""Why are test errors higher than validation errors? Swap one ingredient at a time.

    python scripts/diagnose_test_gap.py EPOCHS SEED [SEED ...]

Same models, same exact ray tracer, 2,000 random pairs for each combination of
validation or test mass maps with validation or test galaxies. Diagnosis only:
nothing is tuned. Writes results/test_gap.json.
"""

import json
import sys

import numpy as np
import torch

from evaluate_test import CONFIG, ROOT, clean_images, load_model
from lens_operator.einstein import einstein_radius
from lens_operator.inputs import load_pairs
from lens_operator.testsets import load
from lens_operator.train import evaluate

COUNT = 2000


def describe(kappa: torch.Tensor, source: torch.Tensor, truth: torch.Tensor) -> dict:
    """Median properties that could make a pair harder."""
    k, s = kappa.flatten(1), source.flatten(1)
    axis = torch.arange(128.0) - 63.5
    light = source.sum((1, 2))
    cx, cy = (source.sum(1) * axis).sum(1) / light, (source.sum(2) * axis).sum(1) / light
    spread = ((source * ((axis[None, None] - cx[:, None, None]) ** 2 + (axis[None, :, None] - cy[:, None, None]) ** 2)).sum((1, 2)) / light).clamp(min=0).sqrt()
    fine = (source[:, 1:, :] - source[:, :-1, :]).flatten(1).norm(dim=1) / s.norm(dim=1)
    return {"kappa_peak": k.amax(1).median().item(), "kappa_median": k.median(1).values.median().item(),
            "source_total_light": light.median().item(), "source_rms_radius_arcsec": spread.median().item() * 3 / 128,
            "source_offset_arcsec": (cx.square() + cy.square()).sqrt().median().item() * 3 / 128,
            "source_sharpness": fine.median().item(), "image_total_light": truth.sum((1, 2)).median().item()}


@torch.no_grad()
def main() -> None:
    epochs, seeds = int(sys.argv[1]), [int(s) for s in sys.argv[2:]]
    val, test = load_pairs("val", COUNT), load()
    pick = torch.from_numpy(np.sort(np.random.default_rng(0).permutation(3000)[:COUNT]))
    fov, source_fov = test["kappa_fov"], test["source_fov"]
    kappa = {"val": val["kappa"], "test": test["kappa"][pick]}
    source = {"val": val["source"], "test": test["source"][pick]}
    radius = {k: torch.cat([einstein_radius(b.cuda(), fov / 128).cpu() for b in v.split(64)]).numpy() for k, v in kappa.items()}
    models = {name: [load_model(name, epochs, s) for s in seeds] for name in ("unet", "fno")}
    edges = CONFIG["einstein_radius_edges_arcsec"]
    # Weight validation images so that their Einstein radii are spread like the test set's.
    fine = np.arange(0, 3.01, 0.25)
    share = {k: np.histogram(r, fine)[0] / COUNT for k, r in radius.items()}
    place = np.digitize(radius["val"], fine) - 1
    weight = (share["test"] / np.maximum(share["val"], 1e-9))[place]
    report = {"pairs": COUNT, "combinations": {}}
    for a in ("val", "test"):
        for b in ("val", "test"):
            truth = clean_images(kappa[a], source[b], fov, source_fov)
            row = {"properties": describe(kappa[a], source[b], truth)}
            for name, runs in models.items():
                e = np.stack([evaluate(m, {"kappa": kappa[a], "source": source[b], "image": truth}, c).numpy() for m, c in runs])
                row[name] = {"mean": float(e.mean()), "mean_per_seed": e.mean(1).tolist(), "median": float(np.median(e, 1).mean()),
                             "by_einstein_radius": {f"{lo}-{hi}": float(e[:, (radius[a] >= lo) & (radius[a] < hi)].mean())
                                                    for lo, hi in zip(edges, edges[1:]) if ((radius[a] >= lo) & (radius[a] < hi)).any()}}
                if a == "val":
                    row[name]["mean_reweighted_to_test_radii"] = float((e.mean(0) * weight).sum() / weight.sum())
            report["combinations"][f"{a} mass, {b} galaxies"] = row
    (ROOT / "results" / "test_gap.json").write_text(json.dumps(report, indent=2) + "\n")
    for k, v in report["combinations"].items():
        print(k, json.dumps(v["properties"]))
        for n in ("unet", "fno"):
            print("   ", n, {q: (round(x, 4) if isinstance(x, float) else x) for q, x in v[n].items() if q != "mean_per_seed"})


if __name__ == "__main__":
    main()
