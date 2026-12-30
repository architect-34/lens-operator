"""Fourier Neural Operator, written from scratch in PyTorch."""

import torch
from torch import nn

from lens_operator.fourier import FourierLayer


class FNOBlock(nn.Module):
    """Global mixing by the Fourier layer plus a per-pixel path.

    The Fourier layer removes high frequencies. The per-pixel path and the
    nonlinearities are the only way the block can make fine detail.
    """

    def __init__(self, width: int, modes: int):
        super().__init__()
        self.fourier = FourierLayer(width, width, modes)
        self.pixel = nn.Conv2d(width, width, 1)
        self.mix = nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.GELU(), nn.Conv2d(2 * width, width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mix(nn.functional.gelu(self.fourier(x) + self.pixel(x)))


class FNO(nn.Module):
    def __init__(self, channels: int = 4, width: int = 32, modes: int = 22, layers: int = 4, padding: int = 32):
        super().__init__()
        self.padding = padding
        self.lift = nn.Sequential(nn.Conv2d(channels, 2 * width, 1), nn.GELU(), nn.Conv2d(2 * width, width, 1))
        self.blocks = nn.ModuleList(FNOBlock(width, modes) for _ in range(layers))
        self.out = nn.Sequential(nn.Conv2d(width, 4 * width, 1), nn.GELU(), nn.Conv2d(4 * width, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        # Lens images are not periodic. The empty border keeps the FFT from
        # joining opposite edges directly.
        x = nn.functional.pad(self.lift(x), (0, self.padding, 0, self.padding))
        for block in self.blocks:
            x = block(x)
        return self.out(x[..., :h, :w])[:, 0]
