"""Does 16-bit inference change the networks' results? 500 random test pairs.

    python scripts/precision_check.py EPOCHS SEED [SEED ...]

Writes results/precision_check.json.
"""

import json
import sys

import numpy as np
import torch

from evaluate_test import ROOT, clean_images, load_model
from lens_operator.testsets import load
from lens_operator.train import predict, relative_l2


@torch.no_grad()
def main() -> None:
    epochs, seeds = int(sys.argv[1]), [int(s) for s in sys.argv[2:]]
    data = load()
    pick = torch.from_numpy(np.sort(np.random.default_rng(0).permutation(3000)[:500]))
    pairs = {k: data[k][pick] for k in ("kappa", "source")}
    truth = clean_images(pairs["kappa"], pairs["source"], data["kappa_fov"], data["source_fov"])
    report = {}
    for name in ("unet", "fno"):
        for seed in seeds:
            model, config = load_model(name, epochs, seed)
            out = {bits: torch.cat([predict(model, pairs, config, slice(i, i + 64), full_precision=bits == 32).cpu() for i in range(0, 500, 64)]) for bits in (16, 32)}
            report[f"{name}_seed{seed}"] = {"test_error_16_bit": relative_l2(out[16], truth).mean().item(), "test_error_32_bit": relative_l2(out[32], truth).mean().item(),
                                            "median_change_from_rounding": relative_l2(out[16], out[32]).median().item()}
            print(name, seed, report[f"{name}_seed{seed}"])
    (ROOT / "results" / "precision_check.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
