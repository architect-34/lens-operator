"""Batched, differentiable single-plane ray tracer on pixel grids.

Two ways to place n pixels across a field of view are in common use:
  edges=False: fov is the full width, so pixels are fov / n apart.
  edges=True:  the first and last pixel centres sit on the edges of the field,
               so pixels are fov / (n - 1) apart.
"""

import torch
import torch.nn.functional as F

from lens_operator.deflection import deflection


def pixel_scale(n: int, fov: float, edges: bool = False) -> float:
    return fov / (n - 1 if edges else n)


def pixel_grid(n: int, fov: float, edges: bool = False, dtype=torch.float32, device=None):
    """Return (x, y) of the pixel centres, each (n, n), centred on zero."""
    axis = (torch.arange(n, dtype=dtype, device=device) - (n - 1) / 2) * pixel_scale(n, fov, edges)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return x, y


def sample(image: torch.Tensor, x: torch.Tensor, y: torch.Tensor, fov: float, edges: bool = False,
           mode: str = "bilinear", padding: str = "zeros") -> torch.Tensor:
    """Interpolate image (B, n, n) at positions x, y (B, h, w) in arcsec."""
    grid = torch.stack((x, y), dim=-1) * (2 / fov)
    return F.grid_sample(image[:, None], grid, mode=mode, padding_mode=padding, align_corners=edges)[:, 0]


def blur(image: torch.Tensor, psf: torch.Tensor, centre: int) -> torch.Tensor:
    """Convolve image (B, n, n) with psf (B, m, m), whose centre is index `centre`.

    Light from outside the image is taken to be zero.
    """
    n, m = image.shape[-1], psf.shape[-1]
    size = n + m - 1
    size += size % 2
    s = (size, size)
    full = torch.fft.irfft2(torch.fft.rfft2(image, s=s) * torch.fft.rfft2(psf, s=s), s=s)
    return full[..., centre : centre + n, centre : centre + n]


def lens(kappa: torch.Tensor, source: torch.Tensor, kappa_fov: float, source_fov: float,
         edges: bool = False, supersample: int = 1, alpha=None) -> torch.Tensor:
    """Lensed image before blurring, (B, n, n), from kappa (B, n, n) and source (B, m, m).

    supersample=k averages k x k rays per pixel, interpolating the deflection
    between pixel centres. k=1 sends one ray through each pixel centre.
    """
    n = kappa.shape[-1]
    scale = pixel_scale(n, kappa_fov, edges)
    alpha_x, alpha_y = deflection(kappa, scale) if alpha is None else alpha
    x, y = pixel_grid(n, kappa_fov, edges, kappa.dtype, kappa.device)
    if supersample == 1:
        return sample(source, x - alpha_x, y - alpha_y, source_fov, edges)

    image = 0
    offsets = [((i + 0.5) / supersample - 0.5) * scale for i in range(supersample)]
    for dy in offsets:
        for dx in offsets:
            xs, ys = (x + dx).expand_as(kappa), (y + dy).expand_as(kappa)
            ax = sample(alpha_x, xs, ys, kappa_fov, edges, "bicubic", "border")
            ay = sample(alpha_y, xs, ys, kappa_fov, edges, "bicubic", "border")
            image = image + sample(source, xs - ax, ys - ay, source_fov, edges)
    return image / supersample**2
