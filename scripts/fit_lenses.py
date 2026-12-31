"""Fit mock lenses. Design: docs/metrics.md.

    python scripts/fit_lenses.py exact SEED

Seed 0 is the set used for every model; seed 1 is a second check of the fit.
Writes results/fit_<model>_seed<seed>.npz (every fit) and .json (pass or fail).
"""

import json
import sys
import time

import numpy as np
import torch

from evaluate_test import IMAGES, ROOT
from lens_operator.fitting import blind_fit, draw_map, to_parameters
from lens_operator.inputs import KAPPA_FOV, SOURCE_FOV
from lens_operator.psf import gaussian_psf
from lens_operator.raytracer import blur, lens
from lens_operator.testsets import load

CONFIG = json.loads((ROOT / "configs" / "fitting.json").read_text())
NAMES, BATCH = ("einstein_radius", "e1", "e2"), 100


def mock_data(seed: int = CONFIG["seed"]) -> dict[str, torch.Tensor]:
    """The same lenses, galaxies and noise every time, whatever model is fitted."""
    rng, count = np.random.default_rng(seed), CONFIG["lenses"]
    truth = to_parameters(*(torch.from_numpy(rng.uniform(*r, count)) for r in (CONFIG["einstein_radius_range_arcsec"], CONFIG["axis_ratio_range"], (0, np.pi))))
    galaxies = np.load(ROOT / "data" / "sources_train.npy", mmap_mode="r")
    pick = rng.choice(np.load(ROOT / "results" / "split.npz")["sources_val"], count, replace=False)
    source = torch.from_numpy(np.stack([galaxies[i] for i in pick]))
    noise = torch.from_numpy(rng.choice(load()["noise_rms"].numpy(), count)).double()
    clean = torch.cat([exact(source[i : i + BATCH].cuda())(draw_map(truth[i : i + BATCH].cuda())).cpu() for i in range(0, count, BATCH)])
    data = clean + noise[:, None, None].float() * torch.from_numpy(rng.standard_normal(clean.shape).astype(np.float32))
    return {"truth": truth, "source": source, "noise": noise, "image": data}


def exact(source: torch.Tensor):
    size, k = IMAGES["psf_pixels"], round(IMAGES["rays_per_pixel"] ** 0.5)
    psf = gaussian_psf(IMAGES["psf_fwhm_arcsec"], KAPPA_FOV / 128, size).to(source.device).expand(len(source), -1, -1)
    return lambda kappa, rows=slice(None): blur(lens(kappa, source[rows], KAPPA_FOV, SOURCE_FOV, supersample=k), psf[: len(kappa)], size // 2)


@torch.no_grad()
def run(make_model, mock: dict) -> dict[str, np.ndarray]:
    parts = []
    for i in range(0, len(mock["truth"]), BATCH):
        source, noise, image = (mock[k][i : i + BATCH].cuda() for k in ("source", "noise", "image"))
        parts.append(blind_fit(make_model(source), image, noise, CONFIG))
    return {k: torch.cat([p[k] for p in parts]).cpu().numpy() for k in parts[0]}


@torch.no_grad()
def main() -> None:
    name, seed = sys.argv[1], int(sys.argv[2])
    if name != "exact":
        raise SystemExit("only the exact ray tracer is available so far")
    mock = mock_data(seed)
    start = time.perf_counter()
    out = run(exact, mock)
    seconds = time.perf_counter() - start
    sigma = np.sqrt(np.diagonal(out["covariance"], axis1=1, axis2=2))
    pull = (out["parameters"] - mock["truth"].numpy()) / sigma
    count, limits = len(pull), CONFIG["pass"]
    checks = {"converged": bool(out["converged"].mean() >= limits["min_converged_fraction"]),
              "few_outliers": bool((np.abs(pull) > 5).any(1).mean() <= limits["max_fraction_beyond_5_sigma"])}
    report = {"model": name, "seed": seed, "lenses": count, "config": CONFIG, "seconds": round(seconds, 1), "converged_fraction": float(out["converged"].mean()),
              "fraction_beyond_5_sigma": float((np.abs(pull) > 5).any(1).mean()), "reduced_chi2_mean": float((out["chi2"] / (128**2 - 3)).mean()),
              "parameters": {}, "checks": checks}
    low, high = limits["pull_sd_range"]
    for i, parameter in enumerate(NAMES):
        error = pull[:, i].std(ddof=1) / count**0.5
        report["parameters"][parameter] = {"mean_pull": float(pull[:, i].mean()), "mean_pull_standard_error": float(error), "pull_sd": float(pull[:, i].std(ddof=1)),
                                      "largest_pull": float(np.abs(pull[:, i]).max()), "median_uncertainty": float(np.median(sigma[:, i])),
                                      "median_absolute_error": float(np.median(np.abs(out["parameters"][:, i] - mock["truth"][:, i].numpy())))}
        checks[f"{parameter}_centred"] = bool(abs(pull[:, i].mean()) <= limits["max_mean_pull_in_standard_errors"] * error)
        checks[f"{parameter}_spread"] = bool(low <= pull[:, i].std(ddof=1) <= high)
    report["passed"] = all(checks.values())
    np.savez_compressed(ROOT / "results" / f"fit_{name}_seed{seed}.npz", truth=mock["truth"].numpy(), noise=mock["noise"].numpy(), **out)
    (ROOT / "results" / f"fit_{name}_seed{seed}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main()
