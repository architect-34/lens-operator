"""Deflection angles from a pixelated mass map."""

import math

import torch


def deflection(kappa: torch.Tensor, pixel_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (alpha_x, alpha_y), each with the same shape as kappa.

    kappa:       (..., N, N). The last axis is x, the one before it is y.
    pixel_scale: pixel width in arcsec. The deflections are in arcsec too.

    alpha(theta) = (1/pi) * sum over pixels of
                   kappa(theta') * (theta - theta') / |theta - theta'|^2 * pixel_scale^2
    """
    N = kappa.shape[-1]
    L = 3 * N - 2  # full linear-convolution length, so nothing wraps around

    # Distances between pixels; zero offset sits at index N-1
    offsets = torch.arange(-(N - 1), N, dtype=kappa.dtype, device=kappa.device) * pixel_scale
    Y, X = torch.meshgrid(offsets, offsets, indexing="ij")
    r2 = X**2 + Y**2
    r2[N - 1, N - 1] = 1.0  # X = Y = 0 here, so the kernel is still 0

    kappa_ft = torch.fft.rfft2(kappa, s=(L, L))

    def convolve(kernel):
        full = torch.fft.irfft2(kappa_ft * torch.fft.rfft2(kernel, s=(L, L)), s=(L, L))
        return full[..., N - 1 : 2 * N - 1, N - 1 : 2 * N - 1] * pixel_scale**2

    alpha_x = convolve(X / (math.pi * r2))
    alpha_y = convolve(Y / (math.pi * r2))
    return alpha_x, alpha_y
