"""Errors of predicted images. Definitions are in docs/metrics.md."""

import numpy as np
import torch
import torch.nn.functional as F


def arc_mask(truth: torch.Tensor, fraction: float) -> torch.Tensor:
    """Pixels brighter than `fraction` of each image's own peak. truth is (B, n, n)."""
    return truth > fraction * truth.amax((1, 2), keepdim=True)


def thick_mask(mask: torch.Tensor, width: int) -> torch.Tensor:
    """Pixels covered by some width x width square lying fully inside the mask (width odd)."""
    p = width // 2
    centres = -F.max_pool2d(-F.pad(mask.float()[:, None], (p,) * 4), width, 1)
    return F.max_pool2d(centres, width, 1, p)[:, 0] > 0.5


def masked_error(prediction: torch.Tensor, truth: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Relative L2 error using only the pixels in mask."""
    return ((prediction - truth) * mask).flatten(1).norm(dim=1) / (truth * mask).flatten(1).norm(dim=1)


def ring_power(image: torch.Tensor, fov: float, width: float, maximum: float) -> torch.Tensor:
    """Power (B, rings) in rings of spatial frequency, in cycles per arcsec."""
    n = image.shape[-1]
    f = torch.fft.fftfreq(n, fov / n, dtype=torch.float64, device=image.device)
    ring = ((f[:, None] ** 2 + f[None, :] ** 2).sqrt() / width).floor().long().flatten()
    rings = round(maximum / width)
    power = torch.fft.fft2(image.double()).abs().square().flatten(1)
    out = torch.zeros(len(image), rings + 1, dtype=torch.float64, device=image.device)
    return out.index_add_(1, ring.clamp(max=rings), power)[:, :rings]


def image_metrics(p: torch.Tensor, t: torch.Tensor, fov: float, config: dict) -> dict[str, torch.Tensor]:
    """Every metric for each image: (B,) or (B, rings) tensors."""
    arc = arc_mask(t, config["arc_fraction_of_peak"])
    thick = arc & thick_mask(arc, config["thin_square_pixels"])
    thin = arc & ~thick
    few = config["min_pixels_thin_and_thick"]
    skip = (thin.sum((1, 2)) < few) | (thick.sum((1, 2)) < few)
    square = (p - t).square()
    rings = (config["frequency_band_width_cycles_per_arcsec"], config["frequency_max_cycles_per_arcsec"])
    truth_power = ring_power(t, fov, *rings)
    out = {"l2": masked_error(p, t, torch.ones_like(arc)), "arc": masked_error(p, t, arc),
           "thin": masked_error(p, t, thin).masked_fill(skip, torch.nan),
           "thick": masked_error(p, t, thick).masked_fill(skip, torch.nan),
           "arc_share": (square * arc).sum((1, 2)) / square.sum((1, 2)),
           "flux": (p.sum((1, 2)) - t.sum((1, 2))) / t.sum((1, 2)),
           "frequency": (ring_power(p - t, fov, *rings) / truth_power).sqrt(),
           "power_ratio": ring_power(p, fov, *rings) / truth_power}
    for fraction in config["arc_fraction_checks"]:
        out[f"arc_{fraction}"] = masked_error(p, t, arc_mask(t, fraction))
    return out


def halo_interval(values: np.ndarray, groups: np.ndarray, draws: int, statistic: str = "mean") -> list[float]:
    """95% interval for the mean or median of values, resampling whole halo groups. NaNs are left out."""
    values, groups = values[np.isfinite(values)], groups[np.isfinite(values)]
    _, place = np.unique(groups, return_inverse=True)
    size = np.bincount(place)
    rng = np.random.default_rng(0)
    if statistic == "mean":
        total = np.bincount(place, weights=values)
        pick = rng.integers(0, len(size), (draws, len(size)))
        result = total[pick].sum(1) / size[pick].sum(1)
    else:
        order = np.argsort(values)
        ordered, place = values[order], place[order]
        result = np.empty(draws)
        for i in range(draws):
            weight = np.bincount(rng.integers(0, len(size), len(size)), minlength=len(size))[place].cumsum()
            result[i] = ordered[np.searchsorted(weight, weight[-1] / 2)]
    return np.percentile(result, [2.5, 97.5]).tolist()
