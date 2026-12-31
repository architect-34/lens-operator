"""Fit mock lenses. Design: docs/metrics.md.

    python scripts/fit_lenses.py exact LENS_SEED
    python scripts/fit_lenses.py unet|fno LENS_SEED EPOCHS TRAINING_SEED

Lens seed 0 is the set used for every model; 1 is a second check of the fit.
Writes results/fit_<label>.npz (every fit) and .json (summary). The pass or
fail check is meant for the exact ray tracer.
"""

import json
import sys
import time

import numpy as np
import torch

from evaluate_test import IMAGES, ROOT, load_model
from lens_operator.bias import bias
from lens_operator.fitting import blind_fit, draw_map, to_parameters
from lens_operator.inputs import KAPPA_FOV, SOURCE_FOV
from lens_operator.psf import gaussian_psf
from lens_operator.raytracer import blur, lens
from lens_operator.testsets import load
from lens_operator.train import predict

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


def network(model, config: dict):
    """A trained network with the same interface as exact()."""
    return lambda source: lambda kappa, rows=slice(None): predict(model, {"kappa": kappa, "source": source[rows]}, config, full_precision=True)


@torch.no_grad()
def run(make_model, mock: dict) -> dict[str, np.ndarray]:
    parts = []
    for i in range(0, len(mock["truth"]), BATCH):
        source, noise, image = (mock[k][i : i + BATCH].cuda() for k in ("source", "noise", "image"))
        parts.append(blind_fit(make_model(source), image, noise, CONFIG))
    return {k: torch.cat([p[k] for p in parts]).cpu().numpy() for k in parts[0]}


@torch.no_grad()
def main() -> None:
    name, seed, label = sys.argv[1], int(sys.argv[2]), f"{sys.argv[1]}_seed{sys.argv[2]}"
    make_model = exact
    if name != "exact":
        epochs, training_seed = int(sys.argv[3]), int(sys.argv[4])
        make_model = network(*load_model(name, epochs, training_seed))
        label = f"{name}_{epochs}ep_seed{training_seed}"
    mock = mock_data(seed)
    start = time.perf_counter()
    out = run(make_model, mock)
    seconds = time.perf_counter() - start
    sigma = np.sqrt(np.diagonal(out["covariance"], axis1=1, axis2=2))
    pull = (out["parameters"] - mock["truth"].numpy()) / sigma
    error = out["parameters"] - mock["truth"].numpy()
    failed = (np.abs(error) > 0.1).any(1)
    count, limits = len(pull), CONFIG["pass"]
    checks = {"converged": bool(out["converged"].mean() >= limits["min_converged_fraction"]),
              "few_outliers": bool((np.abs(pull) > 5).any(1).mean() <= limits["max_fraction_beyond_5_sigma"])}
    report = {"model": label, "lens_seed": seed, "lenses": count, "config": CONFIG, "seconds": round(seconds, 1), "converged_fraction": float(out["converged"].mean()),
              "fraction_beyond_5_sigma": float((np.abs(pull) > 5).any(1).mean()), "reduced_chi2_mean": float((out["chi2"] / (128**2 - 3)).mean()),
              "reduced_chi2_median": float(np.median(out["chi2"] / (128**2 - 3))), "failed_fraction": float(failed.mean()),
              "parameters": {}, "checks": checks}
    low, high = limits["pull_sd_range"]
    for i, parameter in enumerate(NAMES):
        spread = pull[:, i].std(ddof=1) / count**0.5
        mean, standard_error, ratio = bias(out["parameters"][:, i], mock["truth"][:, i].numpy(), sigma[:, i])
        report["parameters"][parameter] = {"mean_pull": float(pull[:, i].mean()), "mean_pull_standard_error": float(spread), "pull_sd": float(pull[:, i].std(ddof=1)),
                                      "largest_pull": float(np.abs(pull[:, i]).max()), "median_uncertainty": float(np.median(sigma[:, i])),
                                      "median_absolute_error": float(np.median(np.abs(error[:, i]))), "median_error": float(np.median(error[:, i])),
                                      "bias": mean, "bias_standard_error": standard_error, "bias_over_median_uncertainty": ratio,
                                      "fraction_within_3_sigma": float((np.abs(pull[:, i]) < 3).mean())}
        checks[f"{parameter}_centred"] = bool(abs(pull[:, i].mean()) <= limits["max_mean_pull_in_standard_errors"] * spread)
        checks[f"{parameter}_spread"] = bool(low <= pull[:, i].std(ddof=1) <= high)
    report["passed"] = all(checks.values())
    np.savez_compressed(ROOT / "results" / f"fit_{label}.npz", truth=mock["truth"].numpy(), noise=mock["noise"].numpy(), **out)
    (ROOT / "results" / f"fit_{label}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main()
