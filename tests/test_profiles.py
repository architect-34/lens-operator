import pytest
import torch

from lens_operator.deflection import deflection
from lens_operator.einstein import einstein_radius
from lens_operator.profiles import elliptical_isothermal
from lens_operator.raytracer import pixel_grid

FOV, N = 7.688719272613525, 128


def draw(radius, q, angle=0.0, n=N, fov=FOV, **more):
    return elliptical_isothermal(*(torch.tensor([v], dtype=torch.float64) for v in (radius, q, angle)), n, fov, **more)


@pytest.mark.parametrize("radius", [0.5, 1.5, 2.6])
def test_round_lens_has_its_einstein_radius(radius):
    assert einstein_radius(draw(radius, 1.0), FOV / N).item() == pytest.approx(radius, abs=0.02)


def test_quarter_turn_and_direction_of_long_axis():
    flat, tall = draw(1.0, 0.6)[0], draw(1.0, 0.6, torch.pi / 2)[0]
    assert torch.allclose(flat.T, tall)
    assert flat[64, 100] > flat[100, 64]  # long axis along x (the last axis)


def test_enough_subpixels():
    a, b = draw(1.5, 0.6, 0.4), draw(1.5, 0.6, 0.4, subpixels=32)
    away = torch.ones(N, N, dtype=torch.bool)
    away[62:66, 62:66] = False
    assert ((a - b).abs() / b)[0][away].max() < 1e-3
    assert (a.sum() / b.sum() - 1).abs() < 1e-3


def test_deflection_approaches_the_exact_infinite_lens_as_the_map_grows():
    """Kormann et al. formula. The mismatch must come from missing outside mass, so it must shrink as 1 / map size."""
    radius, q = 1.5, 0.6
    worst = []
    for grow in (1, 4):
        ax, ay = deflection(draw(radius, q, n=N * grow, fov=FOV * grow), FOV / N)
        x, y = pixel_grid(N * grow, FOV * grow, dtype=torch.float64)
        psi, f = (q**2 * x**2 + y**2).sqrt(), (1 - q**2) ** 0.5
        scale = radius * q**0.5 / f
        off = ((ax[0] - scale * torch.atan(f * x / psi)) ** 2 + (ay[0] - scale * torch.atanh(f * y / psi)) ** 2).sqrt()
        r = (x**2 + y**2).sqrt()
        worst.append(off[(r > 0.3) & (r < 2)].max().item())
    assert worst[0] / worst[1] == pytest.approx(4, rel=0.05)


def test_moving_the_centre_by_whole_pixels_moves_the_map():
    step = FOV / N
    moved = draw(1.0, 0.6, 0.4, centre=(torch.tensor([5 * step]), torch.tensor([-3 * step])))
    assert torch.allclose(moved[0, :-3, 5:], draw(1.0, 0.6, 0.4)[0, 3:, :-5], rtol=1e-4)
