"""The fixed, centred Gaussian blur used for all of our own images."""

import math

import torch


def gaussian_psf(fwhm: float, pixel_scale: float, size: int, dtype=torch.float32) -> torch.Tensor:
    """(size, size) Gaussian summing to 1, centred on pixel (size - 1) / 2. Size must be odd."""
    if size % 2 == 0:
        raise ValueError("size must be odd so that the centre falls on a pixel")
    sigma = fwhm / (2 * math.sqrt(2 * math.log(2))) / pixel_scale
    axis = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
    line = torch.exp(-(axis**2) / (2 * sigma**2))
    psf = line[:, None] * line[None, :]
    return (psf / psf.sum()).to(dtype)
