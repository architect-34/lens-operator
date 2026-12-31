import pytest
import torch

from lens_operator.fast import FastRayTracer
from lens_operator.psf import gaussian_psf
from lens_operator.raytracer import blur, lens


@pytest.mark.parametrize("supersample", [1, 2, 4])
def test_same_image_as_the_plain_ray_tracer(supersample):
    torch.manual_seed(0)
    fov, source_fov = 7.7, 3.0
    kappa, source = 1.5 * torch.rand(3, 128, 128, dtype=torch.float64), torch.rand(3, 128, 128, dtype=torch.float64)
    psf = gaussian_psf(0.1, fov / 128, 21).double()
    psf = psf / psf.sum()
    psf = psf.reshape(21, 21)
    slow = blur(lens(kappa, source, fov, source_fov, supersample=supersample), psf.expand(3, -1, -1), 10)
    fast = FastRayTracer(128, fov, source_fov, psf, supersample, "cpu", torch.float64)(kappa, source)
    assert slow.abs().max() > 0.1
    assert torch.allclose(fast, slow, atol=1e-11, rtol=0)
