"""Check what we believe about the 3,000-set file against the file itself.

Reads only the allowed keys, never the authors' predictions.
Writes results/test_sets_inspection.json.
"""

import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = ("kappa", "source", "observation", "psf", "psf_fwhm", "noise_rms", "kappa_fov", "source_fov")


def spread(values) -> dict:
    values = np.asarray(values, dtype=np.float64)
    names = ("min", "p1", "p16", "median", "p84", "p99", "max")
    return dict(zip(names, np.percentile(values, [0, 1, 16, 50, 84, 99, 100]).round(5).tolist()))


def einstein_radius(kappa: np.ndarray, scale: float) -> float:
    """Largest radius about the mass peak inside which mean kappa is at least 1."""
    row, col = np.unravel_index(kappa.argmax(), kappa.shape)
    y, x = np.indices(kappa.shape)
    r = np.hypot(y - row, x - col).ravel()
    order = r.argsort(kind="stable")
    mean = np.cumsum(kappa.ravel()[order], dtype=np.float64) / np.arange(1, r.size + 1)
    inside = np.flatnonzero(mean >= 1)
    # Area, not the last radius, so the pixel grid does not bias the answer.
    return float(np.sqrt((inside[-1] + 1) / np.pi) * scale) if inside.size else 0.0


def main() -> None:
    path = ROOT / "data" / "final_results_likelihood_ewc_optim_lr1e-6_lam2e5.h5"
    with h5py.File(path) as f:
        d = {key: np.squeeze(f[key][()]) for key in ALLOWED}
    kappa, source, obs, psf = d["kappa"], d["source"], d["observation"], d["psf"]
    n = len(kappa)
    kappa_fov, source_fov = float(d["kappa_fov"]), float(d["source_fov"])

    # Corners are mostly empty sky; the median absolute deviation ignores stray arcs.
    c = 16
    corners = np.concatenate([obs[:, :c, :c], obs[:, :c, -c:], obs[:, -c:, :c], obs[:, -c:, -c:]], axis=1)
    corners = corners.reshape(n, -1)
    centre = np.median(corners, axis=1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(corners - centre), axis=1)

    index = np.arange(psf.shape[-1])
    total = psf.sum((1, 2))
    centroid_y = (psf.sum(2) * index).sum(1) / total
    centroid_x = (psf.sum(1) * index).sum(1) / total

    # Sorted pixel values do not change under flips or 90 degree rotations.
    def distinct(maps):
        return len({np.sort(m, axis=None).tobytes() for m in maps})

    report = {
        "sets": n,
        "nonfinite_values": {k: int((~np.isfinite(v)).sum()) for k, v in d.items()},
        "kappa_fov_arcsec": kappa_fov,
        "source_fov_arcsec": source_fov,
        "kappa_min_per_map": spread(kappa.min((1, 2))),
        "kappa_max_per_map": spread(kappa.max((1, 2))),
        "kappa_nonpositive_pixels": int((kappa <= 0).sum()),
        "source_min_per_map": spread(source.min((1, 2))),
        "source_max_per_map": spread(source.max((1, 2))),
        "observation_max_per_map": spread(obs.max((1, 2))),
        "noise_rms": spread(d["noise_rms"]),
        "measured_corner_noise_over_noise_rms": spread(noise / d["noise_rms"]),
        "corner_median_over_noise_rms": spread(centre[:, 0] / d["noise_rms"]),
        "psf_sum": spread(total),
        "psf_centroid_y": spread(centroid_y),
        "psf_centroid_x": spread(centroid_x),
        "psf_fwhm": spread(d["psf_fwhm"]),
        "distinct_psf_fwhm": len(np.unique(d["psf_fwhm"])),
        "einstein_radius_arcsec": spread([einstein_radius(k, kappa_fov / kappa.shape[-1]) for k in kappa]),
        "distinct_kappa_up_to_flips_and_90deg": distinct(kappa),
        "distinct_source_up_to_flips_and_90deg": distinct(source),
    }
    text = json.dumps(report, indent=2)
    (ROOT / "results" / "test_sets_inspection.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
