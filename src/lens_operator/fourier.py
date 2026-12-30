"""The Fourier layer at the heart of the FNO."""

import torch
from torch import nn


class FourierLayer(nn.Module):
    """Mix channels separately at each low spatial frequency.

    Maps real (B, channels_in, H, W) to real (B, channels_out, H, W), keeping
    `modes` frequencies per direction and removing the rest. The complex
    weights have shape (channels_in, channels_out, modes, modes):
        low:  y frequencies 0 ... modes-1
        high: y frequencies -modes ... -1
    The last axis is the x frequency, 0 ... modes-1. Negative x frequencies are
    not stored, because the image is real and they carry no new information.
    """

    def __init__(self, channels_in: int, channels_out: int, modes: int):
        super().__init__()
        self.channels_out, self.modes = channels_out, modes
        shape = (channels_in, channels_out, modes, modes)
        self.low = nn.Parameter(torch.randn(shape, dtype=torch.cfloat) / channels_in)
        self.high = nn.Parameter(torch.randn(shape, dtype=torch.cfloat) / channels_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        m = self.modes
        if 2 * m > h or m > w // 2 + 1:
            raise ValueError(f"{m} modes do not fit an image of {h} x {w}")
        # FFTs need 32-bit input. norm="forward" makes the coefficients
        # independent of the image size.
        x_ft = torch.fft.rfft2(x.float(), norm="forward")
        out = torch.zeros(len(x), self.channels_out, h, w // 2 + 1, dtype=x_ft.dtype, device=x.device)
        # Negative y frequencies sit at the end of the y axis.
        out[:, :, :m, :m] = torch.einsum("bihw,iohw->bohw", x_ft[:, :, :m, :m], self.low)
        out[:, :, -m:, :m] = torch.einsum("bihw,iohw->bohw", x_ft[:, :, -m:, :m], self.high)
        return torch.fft.irfft2(out, s=(h, w), norm="forward")
