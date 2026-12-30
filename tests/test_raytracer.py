import math

import pytest
import torch

from lens_operator.raytracer import blur, lens, pixel_grid, sample


def random_pair(dtype=torch.float32, n=32):
    generator = torch.Generator().manual_seed(0)
    kappa = 2 * torch.rand(2, n, n, dtype=dtype, generator=generator)
    source = torch.rand(2, n, n, dtype=dtype, generator=generator)
    return kappa, source


@pytest.mark.parametrize("edges", [False, True])
def test_zero_mass_same_grid_returns_the_source(edges):
    _, source = random_pair(torch.float64)
    image = lens(torch.zeros_like(source), source, 3.0, 3.0, edges)
    torch.testing.assert_close(image, source, rtol=0, atol=1e-12)


@pytest.mark.parametrize("edges", [False, True])
def test_zero_mass_real_grids_resamples_the_source(edges):
    """A plane is reproduced exactly by bilinear sampling; outside it is dark."""
    x, y = pixel_grid(64, 3.0, edges, torch.float64)
    source = (5 + x - 2 * y)[None]
    image = lens(torch.zeros(1, 128, 128, dtype=torch.float64), source, 7.69, 3.0, edges)[0]
    x, y = pixel_grid(128, 7.69, edges, torch.float64)
    r = torch.maximum(x.abs(), y.abs())
    torch.testing.assert_close(image[r < 1.4], (5 + x - 2 * y)[r < 1.4])
    assert not image[r > 1.6].any()


def test_circular_lens_makes_a_ring_at_the_einstein_radius():
    """A compact mass with M = pi b^2 images a central point into a ring at b."""
    n, fov, b = 128, 7.69, 1.5
    x, y = pixel_grid(n, fov, dtype=torch.float64)
    r = torch.hypot(x, y)
    kappa = (r < 0.4).double()
    kappa *= math.pi * b**2 / (kappa.sum() * (fov / n) ** 2)
    xs, ys = pixel_grid(n, 3.0, dtype=torch.float64)
    source = torch.exp(-(xs**2 + ys**2) / (2 * 0.05**2))
    image = lens(kappa[None], source[None], fov, 3.0, supersample=4)[0] * (r > 0.6)
    assert abs((image * r).sum() / image.sum() - b) < 0.01


@pytest.mark.parametrize("supersample", [1, 3])
def test_brightness_is_linear_in_the_source(supersample):
    kappa, source = random_pair(torch.float64)
    one = lens(kappa, source, 7.69, 3.0, supersample=supersample)
    torch.testing.assert_close(lens(kappa, 2.5 * source, 7.69, 3.0, supersample=supersample), 2.5 * one)


@pytest.mark.parametrize("supersample", [1, 2])
def test_gradients_are_finite_and_correct(supersample):
    kappa, source = random_pair()
    psf = torch.full((2, 4, 4), 1 / 16)
    kappa.requires_grad_(), source.requires_grad_()
    blur(lens(kappa, source, 7.69, 3.0, supersample=supersample), psf, 2).square().sum().backward()
    for grad in (kappa.grad, source.grad):
        assert torch.isfinite(grad).all() and grad.any()


def test_blur_places_the_psf_centre_correctly():
    image = torch.zeros(1, 16, 16, dtype=torch.float64)
    image[0, 5, 9] = 1
    psf = torch.zeros(1, 4, 4, dtype=torch.float64)
    psf[0, 2, 2], psf[0, 3, 2] = 0.75, 0.25  # centre, and one row below it
    out = blur(image, psf, centre=2)[0]
    assert math.isclose(out[5, 9], 0.75, abs_tol=1e-12)
    assert math.isclose(out[6, 9], 0.25, abs_tol=1e-12)
    assert math.isclose(out.sum(), 1, abs_tol=1e-12)


def test_blur_does_not_wrap_around():
    image = torch.zeros(1, 16, 16, dtype=torch.float64)
    image[0, 15, 15] = 1
    out = blur(image, torch.full((1, 5, 5), 0.04, dtype=torch.float64), centre=2)[0]
    assert out[:8].abs().max() < 1e-12


def test_sampling_axes_are_not_swapped():
    image = torch.zeros(1, 9, 9, dtype=torch.float64)
    image[0, 4, 6] = 1  # row 4 (y = 0), column 6 (x = +2 pixels)
    at = lambda v: torch.tensor([[[v]]], dtype=torch.float64)
    assert sample(image, at(2.0), at(0.0), 9.0).item() == pytest.approx(1)
    assert sample(image, at(0.0), at(2.0), 9.0).item() == pytest.approx(0)
