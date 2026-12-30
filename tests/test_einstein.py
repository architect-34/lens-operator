import pytest
import torch

from lens_operator.einstein import einstein_radius
from lens_operator.raytracer import pixel_grid

FOV, N = 7.69, 128


def isothermal(b, q=1.0, x0=0.0, y0=0.0):
    """Isothermal ellipsoid. Its elliptical critical curve encloses mean kappa 1 and area pi b^2."""
    k = 8  # average over sub-pixels because the centre is steep
    x, y = pixel_grid(N * k, FOV, dtype=torch.float64)
    fine = 0.5 * b / torch.sqrt(q * (x - x0) ** 2 + (y - y0) ** 2 / q)
    return fine.reshape(N, k, N, k).mean((1, 3))


@pytest.mark.parametrize("b", [0.5, 1.1, 1.8, 2.2, 2.6])
def test_circular_lens(b):
    assert einstein_radius(isothermal(b)[None], FOV / N).item() == pytest.approx(b, abs=0.04)


def test_elliptical_and_off_centre_lens():
    kappa = torch.stack([isothermal(1.5, q=0.7), isothermal(2.2, q=0.8, x0=0.8, y0=-0.5)])
    radius = einstein_radius(kappa, FOV / N)
    assert radius.tolist() == pytest.approx([1.5, 2.2], abs=0.06)


def test_weak_map_has_no_radius():
    assert einstein_radius(torch.full((1, 16, 16), 0.5), 0.1).item() == 0
