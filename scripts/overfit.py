"""Can the U-Net memorise 16 examples? Also times training. Writes results/unet_overfit.json."""

import json
from pathlib import Path

import torch

from lens_operator.inputs import OPTIONS, load_pairs
from lens_operator.train import fit

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    data = load_pairs("train", 16)
    report = {}
    for option in OPTIONS:
        config = {"model": "unet", "width": 32, "levels": 4, "source_input": option, "lr": 1e-3, "weight_decay": 1e-4,
                  "batch": 16, "epochs": 3000, "seed": 0}
        torch.cuda.reset_peak_memory_stats()
        model, history, _ = fit(config, data, data, "cuda", report_every=1000)
        report[option] = {"final_relative_l2_on_the_same_16": history[-1]["val"],
                          "ms_per_step": 1e3 * sorted(h["seconds"] for h in history)[1500],
                          "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20,
                          "parameters": sum(p.numel() for p in model.parameters())}
    (ROOT / "results" / "unet_overfit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
