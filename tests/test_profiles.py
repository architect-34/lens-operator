import pytest
import torch

from lens_operator.deflection import deflection
from lens_operator.einstein import einstein_radius
from lens_operator.profiles import critical_mass_per_arcsec2, elliptical_isothermal, truncated_clump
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


@pytest.mark.parametrize("b, a", [(0.005, 0.09), (0.1, 0.4)])
@pytest.mark.parametrize("place", [0.0, 0.017])
def test_clump_has_the_right_mass(b, a, place):
    fov, centre = 60 * a, [torch.tensor([place], dtype=torch.float64)] * 2
    kappa = truncated_clump(*(torch.tensor([v], dtype=torch.float64) for v in (b, a)), centre, 128, fov, 32, 1e-4)
    # A map 30 a in half-width misses about 2 percent of the mass; the exact value inside a circle is known.
    x, y = pixel_grid(128, fov, dtype=torch.float64)
    r = 20 * a
    inside = ((x - place) ** 2 + (y - place) ** 2).sqrt() < r
    exact = torch.pi * b * (r + a - (r**2 + a**2) ** 0.5)
    assert (kappa[0] * inside).sum().item() * (fov / 128) ** 2 == pytest.approx(exact, rel=0.02)


def test_clump_on_the_real_grid_does_not_depend_on_subpixel_position():
    b, a = torch.full((40,), 0.005, dtype=torch.float64), torch.full((40,), 0.09, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    centre = torch.rand(2, 40, dtype=torch.float64, generator=g) * 0.06
    total = truncated_clump(b, a, centre, N, FOV).sum((1, 2))
    assert (total.max() / total.min() - 1).item() < 0.03


def test_critical_mass():
    """Checked against the hand formula c^2 / (4 pi G) with G, c and the solar mass in SI units."""
    a = critical_mass_per_arcsec2(0.5, 2.0, 70, 0.3)
    assert 299792458.0**2 / (4 * torch.pi * 6.6743e-11) * 3.0857e22 / 1.98847e30 == pytest.approx(1.6628e18, rel=2e-3)
    # Distances from the standard flat-universe calculation: 1259, 1726 and 1097 Mpc.
    assert a == pytest.approx(1.6628e18 * 1726 / (1259 * 1097) * (1259 * torch.pi / 648000) ** 2, rel=5e-3)
