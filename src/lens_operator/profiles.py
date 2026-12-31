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


def truncated_clump(strength: torch.Tensor, truncation: torch.Tensor, centre, n: int, fov: float, subpixels: int = 16,
                    core: float = 2e-3) -> torch.Tensor:
    """Pixel-averaged kappa (B, n, n) of b/2 (1/r - 1/sqrt(r^2 + a^2)) at centre (x, y).

    b is `strength` and a is `truncation`, in arcsec. The total is pi a b in
    units of (critical density x arcsec^2). `core` avoids dividing by zero.
    """
    b, a = (v.reshape(-1, 1, 1) for v in (strength, truncation))
    x, y = pixel_grid(n, fov, dtype=b.dtype, device=b.device)
    x, y = (v - c.reshape(-1, 1, 1) for v, c in zip((x, y), centre))
    total = 0
    for i in range(subpixels):
        for j in range(subpixels):
            dx, dy = (((k + 0.5) / subpixels - 0.5) * fov / n for k in (i, j))
            r2 = (x + dx) ** 2 + (y + dy) ** 2 + core**2
            total = total + b / 2 * (1 / r2.sqrt() - 1 / (r2 + a**2).sqrt())
    return total / subpixels**2


def critical_mass_per_arcsec2(z_lens: float, z_source: float, hubble: float, omega_matter: float) -> float:
    """Critical surface density times one square arcsecond, in solar masses, for a flat universe."""
    def comoving(z, steps=10000):  # Mpc, midpoint rule
        zs = (torch.arange(steps, dtype=torch.float64) + 0.5) * z / steps
        return (299792.458 / hubble * z / steps / (omega_matter * (1 + zs) ** 3 + 1 - omega_matter).sqrt()).sum().item()

    near, far = comoving(z_lens), comoving(z_source)
    d_lens, d_source, d_between = near / (1 + z_lens), far / (1 + z_source), (far - near) / (1 + z_source)
    speed_squared_over_4_pi_g = 1.6628e18  # solar masses per Mpc
    return speed_squared_over_4_pi_g * d_source * d_lens / d_between * (torch.pi / 648000) ** 2
