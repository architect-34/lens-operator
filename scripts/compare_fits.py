"""Put the exact and network fits side by side. Rules: docs/metrics.md.

    python scripts/compare_fits.py EPOCHS SEED [SEED ...]

Reads results/fit_*.npz and writes results/fit_comparison.json.
"""

import json
import sys

import numpy as np

from evaluate_test import ROOT
from lens_operator.bias import bias

NAMES, PIXELS = ("einstein_radius", "e1", "e2"), 128**2 - 3


def summary(label: str) -> dict:
    exact = np.load(ROOT / "results" / "fit_exact_seed0.npz")  # the same lenses and noise
    d = np.load(ROOT / "results" / f"fit_{label}.npz")
    error, sigma = d["parameters"] - d["truth"], np.sqrt(np.diagonal(d["covariance"], axis1=1, axis2=2))
    chi2 = d["chi2"] / PIXELS
    good, right = chi2 <= 1 + 3 * (2 / PIXELS) ** 0.5, (np.abs(error) <= 3 * sigma).all(1)
    out = {"converged_fraction": float(d["converged"].mean()), "failed_fits": int((np.abs(error) > 0.1).any(1).sum()), "reduced_chi2_median": float(np.median(chi2)),
           "looks_acceptable": int(good.sum()), "looks_acceptable_and_within_3_sigma": int((good & right).sum()), "within_3_sigma": int(right.sum()),
           "radius_median_absolute_percent_error": float(100 * np.median(np.abs(error[:, 0]) / d["truth"][:, 0])), "parameters": {}}
    for i, name in enumerate(NAMES):
        mean, standard_error, _ = bias(d["parameters"][:, i], d["truth"][:, i], sigma[:, i])
        typical, middle = float(np.median(sigma[:, i])), float(np.median(np.abs(error[:, i])))
        shift = float(np.median(np.abs(d["parameters"][:, i] - exact["parameters"][:, i])))
        out["parameters"][name] = {"median_shift_from_exact_fit": shift, "median_shift_over_uncertainty": shift / typical, "shift_below_half": bool(shift < typical / 2),
                                   "bias": mean, "bias_standard_error": standard_error, "median_error": float(np.median(error[:, i])), "median_absolute_error": middle,
                                   "largest_error": float(np.abs(error[:, i]).max()), "median_uncertainty": typical, "bias_over_uncertainty": mean / typical,
                                   "median_absolute_error_over_uncertainty": middle / typical, "bias_below_half": bool(abs(mean) < typical / 2)}
    out["negligible"] = all(p["bias_below_half"] and p["shift_below_half"] for p in out["parameters"].values())
    return out


def main() -> None:
    truths = [np.load(f)["truth"] for f in sorted((ROOT / "results").glob("fit_*ep_seed*.npz"))]
    assert all(np.array_equal(t, np.load(ROOT / "results" / "fit_exact_seed0.npz")["truth"]) for t in truths)
    epochs, seeds = sys.argv[1], sys.argv[2:]
    labels = ["exact_seed0"] + [f"{m}_{epochs}ep_seed{s}" for m in ("unet", "fno") for s in seeds]
    report = {label: summary(label) for label in labels}
    (ROOT / "results" / "fit_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    for label, r in report.items():
        print(label, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "parameters"})
        for name, p in r["parameters"].items():
            print("  ", name, {k: (round(v, 5) if type(v) is float else v) for k, v in p.items()})


if __name__ == "__main__":
    main()
