import json
from pathlib import Path

import pytest
import torch

from lens_operator.einstein import einstein_radius
from lens_operator.fitting import blind_fit, draw_map, to_parameters
from lens_operator.inputs import KAPPA_FOV
from lens_operator.profiles import elliptical_isothermal

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "fitting.json").read_text())


def toy(p, rows=None):
    """A cheap stand-in for lensing: a ring whose radius and shape follow the parameters."""
    axis = torch.linspace(-3, 3, 48, dtype=torch.float64)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    r, e1, e2 = (v[:, None, None] for v in p.double().unbind(1))
    size = (x**2 * (1 - e1) + y**2 * (1 + e1) - 2 * e2 * x * y).clamp(min=1e-9).sqrt()
    return torch.exp(-((size - r) ** 2) / 0.1) * (1 + 0.2 * x)


def test_parameters_draw_the_intended_map():
    radius, q, angle = (torch.tensor(v, dtype=torch.float64) for v in ([1.2, 1.5, 1.0], [0.5, 0.8, 1.0], [0.3, 2.5, 1.0]))
    a = draw_map(to_parameters(radius, q, angle))
    assert torch.allclose(a, elliptical_isothermal(radius, q, angle, 128, KAPPA_FOV).float(), rtol=1e-5)
    assert einstein_radius(a[2:], KAPPA_FOV / 128).item() == pytest.approx(1.0, abs=0.02)


def test_fit_recovers_truth_without_noise():
    truth = torch.tensor([[1.2, 0.2, -0.1], [1.8, -0.05, 0.25], [1.5, 0.0, 0.0]], dtype=torch.float64)
    out = blind_fit(toy, toy(truth), torch.full((3,), 0.01, dtype=torch.float64), CONFIG, draw=lambda p: p)
    assert out["converged"].all()
    assert torch.allclose(out["parameters"], truth, atol=1e-4)


def test_uncertainties_match_the_scatter():
    g = torch.Generator().manual_seed(0)
    truth = torch.tensor([[1.4, 0.15, 0.1]], dtype=torch.float64).expand(400, 3)
    data = toy(truth) + 0.05 * torch.randn(400, 48, 48, dtype=torch.float64, generator=g)
    out = blind_fit(toy, data, torch.full((400,), 0.05, dtype=torch.float64), CONFIG, draw=lambda p: p)
    pull = (out["parameters"] - truth) / out["covariance"].diagonal(dim1=1, dim2=2).sqrt()
    assert out["converged"].all()
    assert pull.mean(0).abs().max() < 0.2 and (pull.std(0) - 1).abs().max() < 0.12
    assert (out["chi2"] / (48 * 48 - 3)).mean().item() == pytest.approx(1, abs=0.01)
