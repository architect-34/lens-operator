"""Einstein radius estimates from a pixelated mass map."""

import torch


def einstein_radius(kappa: torch.Tensor, pixel_scale: float) -> torch.Tensor:
    """Radius of the largest circle around the mass peak with mean kappa >= 1.

    kappa is (B, N, N). Returns (B,) in arcsec, 0 where no pixel reaches 1.
    The radius comes from the circle's pixel count, so it is not rounded to
    whole pixels. It is too small if the circle runs off the map.
    """
    b, n = kappa.shape[0], kappa.shape[-1]
    peak = kappa.flatten(1).argmax(1)
    index = torch.arange(n, device=kappa.device)
    dy = index[None, :, None] - (peak // n)[:, None, None]
    dx = index[None, None, :] - (peak % n)[:, None, None]
    order = (dx**2 + dy**2).flatten(1).argsort(dim=1, stable=True)
    mass = kappa.flatten(1).gather(1, order).double().cumsum(1)
    count = torch.arange(1, n * n + 1, device=kappa.device)
    inside = ((mass >= count) * count).amax(1)
    return (inside / torch.pi).sqrt() * pixel_scale


def dense_pixel_radius(kappa: torch.Tensor, pixel_scale: float) -> torch.Tensor:
    """The dataset authors' definition: the radius from the mass where kappa > 1."""
    mass = (kappa * (kappa > 1)).sum((1, 2)) * pixel_scale**2
    return (mass / torch.pi).sqrt()
