"""A plain U-Net baseline."""

import torch
from torch import nn


def block(inside: int, outside: int) -> nn.Sequential:
    layers = []
    for a, b in ((inside, outside), (outside, outside)):
        layers += [nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU()]
    return nn.Sequential(*layers)


class UNet(nn.Module):
    """Image size must be divisible by 2 ** levels."""

    def __init__(self, channels: int = 4, width: int = 32, levels: int = 4):
        super().__init__()
        widths = [width * 2**i for i in range(levels + 1)]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([channels, *widths[:-2]], widths[:-1]))
        self.middle = block(widths[-2], widths[-1])
        self.rise = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in zip(widths[-2::-1], widths[:0:-1]))
        self.up = nn.ModuleList(block(2 * a, a) for a in widths[-2::-1])
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
            x = nn.functional.max_pool2d(x, 2)
        x = self.middle(x)
        for rise, layer, skip in zip(self.rise, self.up, reversed(skips)):
            x = layer(torch.cat((rise(x), skip), dim=1))
        return self.out(x)[:, 0]
