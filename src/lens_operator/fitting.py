"""Fit smooth elliptical lenses to images. Any image model can be plugged in."""

import torch

from lens_operator.inputs import KAPPA_FOV
from lens_operator.profiles import elliptical_isothermal


def to_parameters(radius: torch.Tensor, axis_ratio: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """(B, 3): Einstein radius, e1, e2."""
    e = (1 - axis_ratio) / (1 + axis_ratio)
    return torch.stack((radius, e * (2 * angle).cos(), e * (2 * angle).sin()), 1)


def draw_map(parameters: torch.Tensor, n: int = 128, fov: float = KAPPA_FOV) -> torch.Tensor:
    """The one map-drawing function used for the truth and for every fit."""
    radius, e1, e2 = parameters.double().unbind(1)
    e = torch.hypot(e1, e2)
    return elliptical_isothermal(radius, (1 - e) / (1 + e), torch.atan2(e2, e1) / 2, n, fov).float()


def fit(model, data: torch.Tensor, noise: torch.Tensor, start: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
    """Batched Levenberg-Marquardt least squares.

    model(parameters (B, P)) returns (B, ...) images; data has the same shape;
    noise is (B,). Returns the parameters, covariance, chi2 and whether each fit
    converged: the expected drop in chi2 from one more full step is below
    config["converged_below"].
    """
    step = config["difference_step"]
    weight = 1 / noise.double()[:, None]
    count = start.shape[1]

    def limit(p):
        radius = p[:, :1].clamp(*config["limits_radius"])
        size = torch.hypot(p[:, 1:2], p[:, 2:3])
        return torch.cat((radius, p[:, 1:] * (config["limit_ellipticity"] / size.clamp(min=1e-12)).clamp(max=1)), 1)

    def residual(p):
        return (data - model(p)).flatten(1).double() * weight

    def slopes(p):
        """J^T J, J^T r and chi2, with central differences."""
        r = residual(p)
        columns = []
        for i in range(count):
            shift = torch.zeros_like(p)
            shift[:, i] = step
            columns.append((residual(p - shift) - residual(p + shift)) / (2 * step))
        jacobian = torch.stack(columns, 2)
        return jacobian.mT @ jacobian, (jacobian.mT @ r[..., None])[..., 0], r.square().sum(1)

    p = limit(start.double())
    damping = torch.full((len(p),), 1e-2, dtype=torch.float64, device=p.device)
    normal, gradient, chi2 = slopes(p)
    tiny = 1e-9 * torch.eye(count, dtype=torch.float64, device=p.device)
    for _ in range(config["max_iterations"]):
        full = torch.linalg.solve(normal + tiny, gradient)
        if ((full * gradient).sum(1) < config["converged_below"]).all():
            break
        diagonal = torch.diag_embed(normal.diagonal(dim1=1, dim2=2))
        proposal = limit(p + torch.linalg.solve(normal + damping[:, None, None] * diagonal + tiny, gradient))
        new_normal, new_gradient, new_chi2 = slopes(proposal)
        better = new_chi2 < chi2
        p = torch.where(better[:, None], proposal, p)
        normal = torch.where(better[:, None, None], new_normal, normal)
        gradient = torch.where(better[:, None], new_gradient, gradient)
        chi2 = torch.where(better, new_chi2, chi2)
        damping = torch.where(better, damping / 5, damping * 4).clamp(1e-9, 1e9)
    remaining = (torch.linalg.solve(normal + tiny, gradient) * gradient).sum(1)
    return {"parameters": p, "covariance": torch.linalg.inv(normal + tiny), "chi2": chi2, "converged": remaining < config["converged_below"]}


def blind_fit(model, data: torch.Tensor, noise: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
    """Scan round lenses over radius, fit from the best few, keep the lowest chi2."""
    low, high, number = config["start_radii_arcsec"]
    scan = []
    for radius in torch.linspace(low, high, number, dtype=torch.float64):
        p = torch.zeros(len(data), 3, dtype=torch.float64, device=data.device)
        p[:, 0] = radius
        scan.append((((data - model(p)).flatten(1).double() / noise[:, None]) ** 2).sum(1))
    order = torch.stack(scan, 1).argsort(1)[:, : config["starts_kept"]]
    radii = torch.linspace(low, high, number, dtype=torch.float64, device=data.device)
    results = []
    for k in range(config["starts_kept"]):
        p = torch.zeros(len(data), 3, dtype=torch.float64, device=data.device)
        p[:, 0] = radii[order[:, k]]
        results.append(fit(model, data, noise, p, config))
    best = torch.stack([r["chi2"] for r in results], 1).argmin(1)
    rows = torch.arange(len(data), device=data.device)
    return {k: torch.stack([r[k] for r in results], 1)[rows, best] for k in results[0]}
