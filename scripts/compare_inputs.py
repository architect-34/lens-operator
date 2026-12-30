"""U-Net with the source on its native grid against the source on the image grid.

Same pairs, settings and seeds for both. Rule fixed before running: keep the
option with the lower mean validation error; if the gap is within the spread
between seeds, keep "native", which loses no information.
Resumable. Writes results/input_comparison.json.
"""

import json
from pathlib import Path

import numpy as np
import torch

from lens_operator.inputs import OPTIONS, load_pairs
from lens_operator.train import evaluate, fit, relative_l2

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = json.loads((ROOT / "configs" / "input_comparison.json").read_text())
    seeds = config.pop("seeds")
    train, val = load_pairs("train", config.pop("train_pairs")), load_pairs("val", config.pop("val_pairs"))
    mean_image = train["image"].mean(0, keepdim=True)
    baseline = relative_l2(mean_image.expand_as(val["image"]), val["image"])
    errors, runs = {o: [] for o in OPTIONS}, {o: [] for o in OPTIONS}
    for seed in seeds:
        for option in OPTIONS:
            print(f"--- {option}, seed {seed}", flush=True)
            run = {**config, "source_input": option, "seed": seed}
            model, history, full = fit(run, train, val, "cuda", ROOT / "checkpoints" / f"inputs_{option}_{seed}.pt")
            e = evaluate(model, val, full).numpy()
            errors[option].append(e)
            runs[option].append({"seed": seed, "val_mean": float(e.mean()), "val_median": float(np.median(e)),
                                 "train_last_epoch": history[-1]["train"], "minutes": sum(h["seconds"] for h in history) / 60,
                                 "val_history": {h["epoch"]: h["val"] for h in history if "val" in h}})
    means = {o: np.array([r["val_mean"] for r in runs[o]]) for o in OPTIONS}
    gap = means["image_grid"].mean() - means["native"].mean()
    spread = max(m.std(ddof=1) for m in means.values())
    per_pair = np.mean(errors["image_grid"], 0) - np.mean(errors["native"], 0)
    report = {"average_training_image_val_mean": float(baseline.mean()), "runs": runs,
              "val_mean_over_seeds": {o: float(m.mean()) for o, m in means.items()},
              "val_std_over_seeds": {o: float(m.std(ddof=1)) for o, m in means.items()},
              "gap_image_grid_minus_native": float(gap), "fraction_of_pairs_where_native_is_better": float((per_pair > 0).mean()),
              "chosen": "image_grid" if gap < -spread else "native"}
    (ROOT / "results" / "input_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
