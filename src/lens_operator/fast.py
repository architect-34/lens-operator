"""The exact ray tracer, arranged for speed.

Same method and result as deflection() + lens() + blur(), but everything that
does not depend on the lens or the galaxy is computed once, the FFTs use
smaller sizes that are still free of wrap-around, and both deflection components
are interpolated together.
"""

import math

import torch
import torch.nn.functional as F

from lens_operator.raytracer import pixel_grid, sample

BLUR_FFT = 150


class FastRayTracer:
    def __init__(self, n: int, kappa_fov: float, source_fov: float, psf: torch.Tensor, supersample: int, device, dtype=torch.float32):
        """psf: (m, m), centred, odd m. supersample=k sends k x k rays per pixel."""
        m, scale = psf.shape[-1], kappa_fov / n
        if n + m - 1 > BLUR_FFT:
            raise ValueError(f"the blur needs an FFT of at least {n + m - 1}")
        self.n, self.source_fov, self.centre, self.rays = n, source_fov, m // 2, supersample**2
        dx, dy = pixel_grid(2 * n - 1, (2 * n - 1) * scale, dtype=torch.float64)
        r2 = dx**2 + dy**2
        r2[n - 1, n - 1] = 1.0
        kernels = torch.stack((dx, dy)) / (math.pi * r2) * scale**2
        self.kernel_ft = torch.fft.rfft2(kernels, s=(2 * n, 2 * n)).to(device, torch.complex64 if dtype == torch.float32 else torch.complex128)
        self.psf_ft = torch.fft.rfft2(psf.to(device, dtype), s=(BLUR_FFT, BLUR_FFT))
        x, y = pixel_grid(n, kappa_fov, dtype=dtype, device=device)
        shifts = [((i + 0.5) / supersample - 0.5) * scale for i in range(supersample)]
        self.positions = [torch.stack((x + a, y + b)) for b in shifts for a in shifts]  # (2, n, n) each
        self.grids = [p.movedim(0, -1)[None] * (2 / kappa_fov) for p in self.positions]

    def __call__(self, kappa: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        n, b = self.n, len(kappa)
        alpha = torch.fft.irfft2(torch.fft.rfft2(kappa, s=(2 * n, 2 * n))[:, None] * self.kernel_ft, s=(2 * n, 2 * n))[..., n - 1 : 2 * n - 1, n - 1 : 2 * n - 1]
        image = 0
        for position, grid in zip(self.positions, self.grids):
            a = alpha if self.rays == 1 else F.grid_sample(alpha, grid.expand(b, -1, -1, -1), mode="bicubic", padding_mode="border", align_corners=False)
            beta = position - a
            image = image + sample(source, beta[:, 0], beta[:, 1], self.source_fov)
        s = (BLUR_FFT, BLUR_FFT)
        full = torch.fft.irfft2(torch.fft.rfft2(image / self.rays, s=s) * self.psf_ft, s=s)
        return full[..., self.centre : self.centre + n, self.centre : self.centre + n]
