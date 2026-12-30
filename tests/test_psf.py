import pytest
import torch

from lens_operator.psf import gaussian_psf


def test_normalised_centred_and_right_width():
    psf = gaussian_psf(0.4, 0.06, 41, torch.float64)
    axis = (torch.arange(41) - 20) * 0.06
    assert psf.sum().item() == pytest.approx(1)
    assert (psf.sum(0) * axis).sum().item() == pytest.approx(0, abs=1e-12)
    sigma = (psf.sum(0) * axis**2).sum().sqrt().item()
    assert 2.3548 * sigma == pytest.approx(0.4, rel=1e-3)


def test_even_size_is_refused():
    with pytest.raises(ValueError):
        gaussian_psf(0.1, 0.06, 20)
