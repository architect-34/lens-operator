"""Train one model on the full training set. Resumable: run the same command again.

    python scripts/train_full.py unet|fno EPOCHS SEED

Writes results/full_<model>_<epochs>ep_seed<seed>.json and a checkpoint per epoch.
Uses validation pairs only for reporting. Never reads the 3,000 test sets.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from lens_operator.inputs import load_pairs
from lens_operator.loader import training_pairs_on_disk
from lens_operator.train import count_parameters, evaluate, fit

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    name, epochs, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    config = {**json.loads((ROOT / "configs" / "models.json").read_text())[name], "source_input": "native",
              "lr": 1e-3, "weight_decay": 1e-4, "batch": 16, "epochs": epochs, "seed": seed}
    label = f"full_{name}_{epochs}ep_seed{seed}"
    train, val = training_pairs_on_disk(), load_pairs("val")
    model, history, full = fit(config, train, val, "cuda", ROOT / "checkpoints" / f"{label}.pt", report_every=1)
    e = evaluate(model, val, full).numpy()
    report = {"config": full, "parameters": count_parameters(model), "train_pairs": len(train), "val_pairs": len(e),
              "val_relative_l2": {"mean": float(e.mean()), **{f"p{p}": float(np.percentile(e, p)) for p in (1, 16, 50, 84, 99)}},
              "train_last_epoch": history[-1]["train"], "training_minutes": sum(h["seconds"] for h in history) / 60,
              "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20, "history": history}
    (ROOT / "results" / f"{label}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("history", "config")}, indent=1))


if __name__ == "__main__":
    main()
