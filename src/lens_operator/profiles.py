"""Analytic lenses drawn on the finite pixel grid."""

import torch

from lens_operator.raytracer import pixel_grid


def elliptical_isothermal(radius: torch.Tensor, axis_ratio: torch.Tensor, angle: torch.Tensor, n: int, fov: float,
                          subpixels: int = 8, core: float = 1e-3, centre=None) -> torch.Tensor:
    """Pixel-averaged kappa (B, n, n) of singular isothermal ellipsoids.

    kappa = radius / (2 sqrt(q x'^2 + y'^2 / q)), with x' along the long axis,
    which is turned by `angle` (radians) from +x towards +y. For q = 1, radius
    is the Einstein radius in arcsec. Mass outside the map is missing.
    `core` only avoids dividing by zero at the exact centre. `centre` is an
    optional pair of (B,) tensors, the lens position (x, y) in arcsec.
    """
    radius, q, angle = (v.reshape(-1, 1, 1) for v in (radius, axis_ratio, angle))
    x, y = pixel_grid(n, fov, dtype=radius.dtype, device=radius.device)
    if centre is not None:
        x, y = (v - c.reshape(-1, 1, 1) for v, c in zip((x, y), centre))
    total = 0
    for i in range(subpixels):
        for j in range(subpixels):
            dx, dy = (((k + 0.5) / subpixels - 0.5) * fov / n for k in (i, j))
            along = (x + dx) * angle.cos() + (y + dy) * angle.sin()
            across = (y + dy) * angle.cos() - (x + dx) * angle.sin()
            total = total + radius / (2 * (q * along**2 + across**2 / q + core**2).sqrt())
    return total / subpixels**2
