"""Fit smooth elliptical lenses to images. Any image model can be plugged in."""

import math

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


def fit(model, data: torch.Tensor, noise: torch.Tensor, start: torch.Tensor, config: dict, draw=draw_map) -> dict[str, torch.Tensor]:
    """Batched Levenberg-Marquardt least squares.

    draw(parameters (B, 3)) gives mass maps and model(maps, rows) gives the
    images of lenses `rows` of the batch, shaped like data[rows]. noise is (B,).
    Returns the parameters, covariance, chi2 and whether each fit converged: the
    expected drop in chi2 from one more full step is below
    config["converged_below"].
    """
    step, count = config["difference_step"], start.shape[1]

    def limit(p):
        radius = p[:, :1].clamp(*config["limits_radius"])
        size = torch.hypot(p[:, 1:2], p[:, 2:3])
        return torch.cat((radius, p[:, 1:] * (config["limit_ellipticity"] / size.clamp(min=1e-12)).clamp(max=1)), 1)

    def slopes(p, rows):
        """J^T J, J^T r and chi2, with central differences."""
        def residual(q):
            return (data[rows] - model(draw(q), rows)).flatten(1).double() / noise[rows, None]
        r = residual(p)
        columns = []
        for i in range(count):
            shift = torch.zeros_like(p)
            shift[:, i] = step
            columns.append((residual(p - shift) - residual(p + shift)) / (2 * step))
        jacobian = torch.stack(columns, 2)
        return jacobian.mT @ jacobian, (jacobian.mT @ r[..., None])[..., 0], r.square().sum(1)

    p = limit(start.double())
    tiny = 1e-9 * torch.eye(count, dtype=torch.float64, device=p.device)
    normal, gradient, chi2 = slopes(p, torch.arange(len(p), device=p.device))
    damping = torch.full_like(chi2, 1e-2)

    def expected_drop():
        return (torch.linalg.solve(normal + tiny, gradient) * gradient).sum(1)

    for _ in range(config["max_iterations"]):
        rows = torch.nonzero(expected_drop() >= config["converged_below"])[:, 0]  # skip finished lenses
        if len(rows) == 0:
            break
        damped = normal[rows] + damping[rows, None, None] * torch.diag_embed(normal[rows].diagonal(dim1=1, dim2=2)) + tiny
        proposal = limit(p[rows] + torch.linalg.solve(damped, gradient[rows]))
        new_normal, new_gradient, new_chi2 = slopes(proposal, rows)
        better = new_chi2 < chi2[rows]
        good = rows[better]
        p[good], normal[good], gradient[good], chi2[good] = proposal[better], new_normal[better], new_gradient[better], new_chi2[better]
        damping[rows] = torch.where(better, damping[rows] / 5, damping[rows] * 4).clamp(1e-9, 1e9)
    return {"parameters": p, "covariance": torch.linalg.inv(normal + tiny), "chi2": chi2, "converged": expected_drop() < config["converged_below"]}


def starting_lenses(config: dict) -> torch.Tensor:
    """Round and elongated lenses over a range of radii, (starts, 3)."""
    low, high, number = config["start_radii_arcsec"]
    shapes = [(0.0, 0.0)]
    for e in config["start_ellipticities"]:
        for k in range(config["start_directions"]):
            angle = 2 * math.pi * k / config["start_directions"]
            shapes.append((e * math.cos(angle), e * math.sin(angle)))
    return torch.tensor([(r, *shape) for r in torch.linspace(low, high, number, dtype=torch.float64).tolist() for shape in shapes], dtype=torch.float64)


def blind_fit(model, data: torch.Tensor, noise: torch.Tensor, config: dict, draw=draw_map) -> dict[str, torch.Tensor]:
    """Try every starting lens, fit from the best few, keep the lowest chi2."""
    starts, rows = starting_lenses(config).to(data.device), torch.arange(len(data), device=data.device)
    scan = []
    for start in starts:
        kappa = draw(start[None])  # the same map for every lens
        scan.append(((data - model(kappa.expand(len(data), *kappa.shape[1:]), rows)).flatten(1).double() / noise[:, None]).square().sum(1))
    order = torch.stack(scan, 1).argsort(1)[:, : config["starts_kept"]]
    results = [fit(model, data, noise, starts[order[:, k]].clone(), config, draw) for k in range(config["starts_kept"])]
    best = torch.stack([r["chi2"] for r in results], 1).argmin(1)
    return {k: torch.stack([r[k] for r in results], 1)[rows, best] for k in results[0]}
