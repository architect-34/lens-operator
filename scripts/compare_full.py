"""Compare the trained U-Net and FNO on the same validation pairs.

    python scripts/compare_full.py EPOCHS SEED

The interval resamples halo groups, not images, because one halo appears in
many images. It does not include the spread between training seeds.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from lens_operator.inputs import load_pairs
from lens_operator.train import build, evaluate

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    epochs, seed = int(sys.argv[1]), int(sys.argv[2])
    val, errors = load_pairs("val"), {}
    for name in ("unet", "fno"):
        label = f"full_{name}_{epochs}ep_seed{seed}"
        state = torch.load(ROOT / "checkpoints" / f"{label}.pt", map_location="cuda", weights_only=True)
        if state["epoch"] != epochs:
            raise SystemExit(f"{label} has only finished epoch {state['epoch']}")
        model = build(state["config"]).to("cuda", memory_format=torch.channels_last)
        model.load_state_dict(state["model"])
        errors[name] = evaluate(model, val, state["config"]).cpu().numpy().astype(np.float64)
        saved = json.loads((ROOT / "results" / f"{label}.json").read_text())["val_relative_l2"]["mean"]
        if abs(errors[name].mean() - saved) > 1e-4:
            raise SystemExit(f"{label}: {errors[name].mean()} differs from the saved {saved}")
    difference = errors["fno"] - errors["unet"]
    groups = np.load(ROOT / "results" / "split.npz")["kappa_group"][np.load(ROOT / "data" / "pairs_val.npz")["kappa"]]
    _, place = np.unique(groups, return_inverse=True)
    size, total = np.bincount(place), np.bincount(place, weights=difference)
    pick = np.random.default_rng(0).integers(0, len(size), (10000, len(size)))
    boot = total[pick].sum(1) / size[pick].sum(1)
    report = {"epochs": epochs, "seed": seed, "pairs": len(difference), "halo_groups": len(size),
              "mean_error": {k: float(v.mean()) for k, v in errors.items()},
              "median_error": {k: float(np.median(v)) for k, v in errors.items()},
              "fno_minus_unet": {"mean": float(difference.mean()), "ci95_over_halos": np.percentile(boot, [2.5, 97.5]).tolist()},
              "unet_better_fraction": float((difference > 0).mean()),
              "error_correlation": float(np.corrcoef(errors["unet"], errors["fno"])[0, 1])}
    (ROOT / "results" / f"compare_full_{epochs}ep_seed{seed}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
