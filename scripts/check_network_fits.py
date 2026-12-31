"""Are the network fits' errors the network's fault or the optimiser's?

    python scripts/check_network_fits.py unet|fno EPOCHS TRAINING_SEED

For the first 100 lenses, fits again starting from the true lens. If that does
not find a clearly lower chi2, the finished fit is the network's own best answer.
Writes results/check_fit_<label>.json.
"""

import json
import sys

import numpy as np
import torch

from evaluate_test import ROOT, load_model
from fit_lenses import BATCH, CONFIG, mock_data, network
from lens_operator.fitting import draw_map, fit


@torch.no_grad()
def main() -> None:
    name, epochs, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    label = f"{name}_{epochs}ep_seed{seed}"
    saved, mock = np.load(ROOT / "results" / f"fit_{label}.npz"), mock_data()
    source, noise, image, truth = (mock[k][:BATCH].cuda() for k in ("source", "noise", "image", "truth"))
    model = network(*load_model(name, epochs, seed))(source)
    old = torch.from_numpy(saved["parameters"][:BATCH]).cuda()
    old_chi2 = torch.from_numpy(saved["chi2"][:BATCH]).cuda()
    sigma = torch.from_numpy(np.sqrt(np.diagonal(saved["covariance"][:BATCH], axis1=1, axis2=2)).copy()).cuda()

    def chi2(p):
        rows = torch.arange(len(p), device=p.device)
        return ((image - model(draw_map(p), rows)).flatten(1).double() / noise[:, None]).square().sum(1)

    report = {"model": label, "lenses": BATCH, "converged_before": float(saved["converged"][:BATCH].mean()),
              "largest_chi2_recompute_difference": float((chi2(old) - old_chi2).abs().max()),
              "median_chi2_at_truth_minus_fit": float((chi2(truth) - old_chi2).median())}
    for key, out in (("from_truth", fit(model, image, noise, truth, CONFIG)),):
        drop, moved = old_chi2 - out["chi2"], (out["parameters"] - old).abs()
        error, old_error = (out["parameters"] - truth), (old - truth)
        report[key] = {"converged": float(out["converged"].double().mean()), "median_chi2_drop": float(drop.median()), "largest_chi2_drop": float(drop.max()),
                       "fraction_dropping_over_1": float((drop > 1).double().mean()), "fraction_dropping_over_9": float((drop > 9).double().mean()),
                       "median_move": moved.median(0).values.tolist(), "median_move_over_sigma": (moved / sigma).median(0).values.tolist(),
                       "bias_before": old_error.mean(0).tolist(), "bias_after": error.mean(0).tolist(),
                       "median_absolute_error_before": old_error.abs().median(0).values.tolist(), "median_absolute_error_after": error.abs().median(0).values.tolist()}
    (ROOT / "results" / f"check_fit_{label}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
