import math

import torch

from lens_operator.deflection import deflection


def brute_force(kappa, scale):
    """The same sum with explicit loops: slow, but hard to get wrong."""
    n = kappa.shape[-1]
    ax, ay = torch.zeros_like(kappa), torch.zeros_like(kappa)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for m in range(n):
                    dx, dy = (j - m) * scale, (i - k) * scale
                    r2 = dx**2 + dy**2
                    if r2 > 0:
                        ax[i, j] += kappa[k, m] * dx / r2 * scale**2 / math.pi
                        ay[i, j] += kappa[k, m] * dy / r2 * scale**2 / math.pi
    return ax, ay


def test_zero_mass():
    ax, ay = deflection(torch.zeros(16, 16), 0.1)
    assert ax.shape == ay.shape == (16, 16)
    assert not ax.any() and not ay.any()


def test_tiny_example():
    """One pixel of kappa = 1 in the middle of a 5 x 5 map, 1 arcsec pixels."""
    kappa = torch.zeros(5, 5, dtype=torch.float64)
    kappa[2, 2] = 1
    ax, ay = deflection(kappa, 1.0)
    expected = {  # (row, column): (alpha_x, alpha_y)
        (2, 2): (0, 0),
        (2, 3): (1 / math.pi, 0),
        (2, 4): (1 / (2 * math.pi), 0),
        (2, 1): (-1 / math.pi, 0),
        (3, 2): (0, 1 / math.pi),
        (3, 3): (1 / (2 * math.pi), 1 / (2 * math.pi)),
    }
    for pixel, (x, y) in expected.items():
        assert math.isclose(ax[pixel], x, abs_tol=1e-12), pixel
        assert math.isclose(ay[pixel], y, abs_tol=1e-12), pixel


def test_matches_brute_force():
    """Random maps, even and odd sizes. Fails if the FFT wraps around."""
    generator = torch.Generator().manual_seed(0)
    for n in (7, 8):
        kappa = torch.rand(n, n, dtype=torch.float64, generator=generator)
        for ours, exact in zip(deflection(kappa, 0.3), brute_force(kappa, 0.3)):
            torch.testing.assert_close(ours, exact, rtol=0, atol=1e-12)


def test_compact_disc_acts_like_point_mass_outside():
    """Outside a circular mass M, alpha = M / (pi r), pointing outward."""
    n, scale, radius = 128, 7.69 / 128, 0.5
    axis = (torch.arange(n, dtype=torch.float64) - (n - 1) / 2) * scale
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    r = torch.hypot(x, y)
    kappa = 3.0 * (r < radius).double()
    mass = kappa.sum() * scale**2
    ax, ay = deflection(kappa, scale)
    outside = r > 1.5 * radius
    expected = mass / (math.pi * r[outside])
    radial = ((ax * x + ay * y) / r)[outside]
    sideways = ((ay * x - ax * y) / r)[outside]
    assert ((radial - expected).abs() / expected).max() < 0.005
    assert (sideways.abs() / expected).max() < 0.005


def test_batch_matches_single_maps():
    generator = torch.Generator().manual_seed(1)
    kappa = torch.rand(3, 2, 16, 16, generator=generator)
    ax, ay = deflection(kappa, 0.1)
    assert ax.shape == ay.shape == kappa.shape
    one_x, one_y = deflection(kappa[2, 1], 0.1)
    torch.testing.assert_close(ax[2, 1], one_x)
    torch.testing.assert_close(ay[2, 1], one_y)


def test_dtype_gradients_and_input_untouched():
    kappa = torch.rand(16, 16, requires_grad=True)
    before = kappa.detach().clone()
    ax, ay = deflection(kappa, 0.1)
    assert ax.dtype == ay.dtype == torch.float32
    (ax.square().sum() + ay.square().sum()).backward()
    assert torch.isfinite(kappa.grad).all() and kappa.grad.any()
    assert torch.equal(kappa.detach(), before)
