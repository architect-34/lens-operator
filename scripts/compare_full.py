"""Compare the trained U-Net and FNO on the same validation pairs.

    python scripts/compare_full.py EPOCHS SEED [SEED ...]

Two separate uncertainties are reported. Spread between seeds is the sample
standard deviation of each model's mean error. The interval on the difference
averages over the seeds and resamples halo groups, not images, because one
halo appears in many images.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from lens_operator.inputs import load_pairs
from lens_operator.train import build, evaluate

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("unet", "fno")


def pair_errors(name: str, epochs: int, seed: int, val: dict) -> np.ndarray:
    """Error on every pair, checked against the mean saved after training."""
    label = f"full_{name}_{epochs}ep_seed{seed}"
    state = torch.load(ROOT / "checkpoints" / f"{label}.pt", map_location="cuda", weights_only=True)
    if state["epoch"] != epochs:
        raise SystemExit(f"{label} has only finished epoch {state['epoch']}")
    model = build(state["config"]).to("cuda", memory_format=torch.channels_last)
    model.load_state_dict(state["model"])
    errors = evaluate(model, val, state["config"]).cpu().numpy().astype(np.float64)
    saved = json.loads((ROOT / "results" / f"{label}.json").read_text())["val_relative_l2"]["mean"]
    if abs(errors.mean() - saved) > 1e-4:
        raise SystemExit(f"{label}: {errors.mean()} differs from the saved {saved}")
    return errors


def main() -> None:
    epochs, seeds = int(sys.argv[1]), [int(s) for s in sys.argv[2:]]
    val = load_pairs("val")
    errors = {m: np.stack([pair_errors(m, epochs, s, val) for s in seeds]) for m in MODELS}
    means = {m: e.mean(1) for m, e in errors.items()}
    difference = (errors["fno"] - errors["unet"]).mean(0)
    groups = np.load(ROOT / "results" / "split.npz")["kappa_group"][np.load(ROOT / "data" / "pairs_val.npz")["kappa"]]
    _, place = np.unique(groups, return_inverse=True)
    size, total = np.bincount(place), np.bincount(place, weights=difference)
    pick = np.random.default_rng(0).integers(0, len(size), (10000, len(size)))
    boot = total[pick].sum(1) / size[pick].sum(1)
    report = {"epochs": epochs, "seeds": seeds, "pairs": len(difference), "halo_groups": len(size),
              "models": {m: {"mean_per_seed": means[m].tolist(), "mean": float(means[m].mean()),
                             "sd_between_seeds": float(means[m].std(ddof=1)) if len(seeds) > 1 else None,
                             "median_per_seed": np.median(errors[m], 1).tolist(),
                             "p99_per_seed": np.percentile(errors[m], 99, axis=1).tolist()} for m in MODELS},
              "fno_minus_unet": {"mean": float(difference.mean()), "ci95_over_halos": np.percentile(boot, [2.5, 97.5]).tolist(),
                                 "smallest_and_largest_over_seed_choices": [float(means["fno"].min() - means["unet"].max()),
                                                                            float(means["fno"].max() - means["unet"].min())]},
              "unet_better_fraction_per_seed": (errors["fno"] > errors["unet"]).mean(1).tolist(),
              "halo_groups_where_unet_better": float((total > 0).mean())}
    (ROOT / "results" / f"compare_full_{epochs}ep.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
