"""Reproduce the published observations and measure the ray tracer's own error.

1. Chi-squared on the 2,936 sets not used to choose conventions.
2. Numerical error of one ray per pixel, against finer calculations.
Writes results/raytracer_validation.json and results/raytracer_validation.npz.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch

from lens_operator.deflection import deflection
from lens_operator.raytracer import blur, lens
from lens_operator.testsets import load, split

ROOT = Path(__file__).resolve().parents[1]
PSF_CENTRE = 10
# The published deflections are larger than a consistent pixel grid gives by
# exactly this factor (see geometry_diagnosis.json). Used only to reproduce
# the published images, never to make our own.
PUBLISHED_ALPHA_FACTOR = 128 / 127
OUTLIER_SIGMA = 5


def percentiles(values) -> dict:
    return {f"p{p:g}": float(np.percentile(values, p)) for p in (0, 1, 16, 50, 84, 99, 100)}


def reproduce(data, index, factor):
    chi2, arc_chi2, arc_n = [], [], []
    for i in np.array_split(index, len(index) // 128 + 1):
        kappa, source, obs, psf = (data[k][i].cuda() for k in ("kappa", "source", "observation", "psf"))
        rms = data["noise_rms"][i].cuda()[:, None, None]
        model = blur(lens(factor * kappa, source, data["kappa_fov"], data["source_fov"]), psf, PSF_CENTRE)
        z2 = ((obs - model) / rms).double() ** 2
        arc = model > 3 * rms
        chi2.append(z2.mean((1, 2)).cpu())
        arc_n.append(arc.sum((1, 2)).cpu())
        arc_chi2.append((z2 * arc).sum((1, 2)).cpu() / arc_n[-1])
    return [torch.cat(v).numpy() for v in (chi2, arc_chi2, arc_n)]


def numerical_error(data, index):
    """Relative L2 difference after blurring, in float64, on our own consistent grid."""
    fov, source_fov = data["kappa_fov"], data["source_fov"]
    names = ("1 ray vs 64", "4 rays vs 64", "16 rays vs 64", "1 ray, pixel deflection vs 3x finer mass grid")
    errors = {name: [] for name in names}
    for i in np.array_split(index, len(index) // 16):
        kappa, source, psf = (data[k][i].cuda().double() for k in ("kappa", "source", "psf"))
        alpha = deflection(kappa, fov / 128)
        images = {k: blur(lens(kappa, source, fov, source_fov, supersample=k, alpha=alpha), psf, PSF_CENTRE)
                  for k in (1, 2, 4, 8)}
        # Splitting each uniform pixel 3 x 3 keeps the pixel centres but treats
        # the mass as filling the pixel instead of sitting at its centre.
        fine = kappa.repeat_interleave(3, -1).repeat_interleave(3, -2)
        fine_alpha = [a[:, 1::3, 1::3] for a in deflection(fine, fov / 384)]
        finer = blur(lens(kappa, source, fov, source_fov, alpha=fine_alpha), psf, PSF_CENTRE)
        for name, a, b in ((names[0], images[1], images[8]), (names[1], images[2], images[8]),
                           (names[2], images[4], images[8]), (names[3], images[1], finer)):
            errors[name] += ((a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1)).tolist()
    return errors


@torch.no_grad()
def main() -> None:
    data = load()
    _, check = split()
    chi2, arc_chi2, arc_n = reproduce(data, check, PUBLISHED_ALPHA_FACTOR)
    plain_chi2, plain_arc, _ = reproduce(data, check, 1.0)
    # Pure Gaussian noise gives chi-squared per pixel 1 +- sqrt(2 / pixels).
    z = (chi2 - 1) / math.sqrt(2 / 128**2)
    arc_z = (arc_chi2 - 1) / np.sqrt(2 / arc_n)
    outlier = np.flatnonzero((np.abs(z) > OUTLIER_SIGMA) | (np.abs(arc_z) > OUTLIER_SIGMA))
    errors = numerical_error(data, check[:: len(check) // 256][:256])
    report = {
        "sets": len(check),
        "alpha_factor": PUBLISHED_ALPHA_FACTOR,
        "psf_centre_index": PSF_CENTRE,
        "chi2_per_pixel": percentiles(chi2),
        "chi2_scatter": float(chi2.std()), "chi2_scatter_expected_from_noise": math.sqrt(2 / 128**2),
        "arc_chi2_per_pixel": percentiles(arc_chi2),
        "arc_pixels_per_image": percentiles(arc_n),
        "without_alpha_factor": {"chi2_per_pixel": percentiles(plain_chi2), "arc_chi2_per_pixel": percentiles(plain_arc)},
        "outliers_beyond_5_sigma": len(outlier),
        "outliers": [{"set": int(check[j]), "chi2": float(chi2[j]), "arc_chi2": float(arc_chi2[j]), "arc_sigma": float(arc_z[j]),
                      "noise_rms": float(data["noise_rms"][check[j]]), "psf_fwhm": float(data["psf_fwhm"][check[j]]),
                      "kappa_max": float(data["kappa"][check[j]].max())}
                     for j in outlier[np.argsort(-arc_z[outlier])][:20]],
        "outlier_median_noise_rms": float(np.median(data["noise_rms"][check[outlier]])) if len(outlier) else None,
        "all_median_noise_rms": float(np.median(data["noise_rms"][check])),
        "numerical_error_relative_l2": {k: percentiles(v) for k, v in errors.items()},
    }
    text = json.dumps(report, indent=2)
    (ROOT / "results" / "raytracer_validation.json").write_text(text + "\n")
    np.savez_compressed(ROOT / "results" / "raytracer_validation.npz", index=check, chi2=chi2, arc_chi2=arc_chi2, arc_n=arc_n,
                        plain_chi2=plain_chi2, plain_arc_chi2=plain_arc, **{f"error_{i}": v for i, v in enumerate(errors.values())})
    print(text)


if __name__ == "__main__":
    main()
