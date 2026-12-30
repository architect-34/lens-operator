"""Turn (mass map, galaxy) pairs into network input channels.

Two ways to give the network the source galaxy:
  "native":     its own 3 arcsec, 128 x 128 grid. Sharp, but pixel (i, j) of
                this channel is a different sky position from pixel (i, j) of
                the mass map.
  "image_grid": resampled onto the 7.69 arcsec image grid. Positions line up,
                but the galaxy covers only about 50 x 50 pixels.
The target image is always rendered from the native source.
"""

from pathlib import Path

import numpy as np
import torch

from lens_operator.raytracer import pixel_grid, sample

ROOT = Path(__file__).resolve().parents[2]
KAPPA_FOV, SOURCE_FOV = 7.688719272613525, 3.0
OPTIONS = ("native", "image_grid")


def source_on_image_grid(source: torch.Tensor, n: int = 128, average: int = 1) -> torch.Tensor:
    """Resample (B, m, m) sources onto the image grid.

    One point per pixel gives smaller lensing errors than averaging over the
    pixel (results/resampling_error.json), so it is the default.
    """
    x, y = pixel_grid(n * average, KAPPA_FOV, dtype=source.dtype, device=source.device)
    b = len(source)
    fine = sample(source, x.expand(b, -1, -1), y.expand(b, -1, -1), SOURCE_FOV)
    return torch.nn.functional.avg_pool2d(fine[:, None], average)[:, 0]


def network_input(kappa: torch.Tensor, source: torch.Tensor, option: str, log_mean: float, log_std: float) -> torch.Tensor:
    """(B, 4, n, n): scaled log kappa, source, and x and y from -1 to 1."""
    if option == "image_grid":
        source = source_on_image_grid(source, kappa.shape[-1])
    elif option != "native":
        raise ValueError(option)
    x, y = pixel_grid(kappa.shape[-1], 2.0, dtype=kappa.dtype, device=kappa.device)
    return torch.stack(((kappa.log() - log_mean) / log_std, source, x.expand_as(kappa), y.expand_as(kappa)), dim=1)


def load_pairs(part: str, count: int | None = None, seed: int = 0) -> dict:
    """Load mass maps, galaxies and images. A given seed always picks the same nested subsets."""
    pairs = np.load(ROOT / "data" / f"pairs_{part}.npz")
    total = len(pairs["kappa"])
    pick = np.sort(np.random.default_rng(seed).permutation(total)[:count])

    def gather(name, index):
        maps = np.load(ROOT / "data" / f"{name}.npy", mmap_mode="r")
        out = np.empty((len(index), *maps.shape[1:]), np.float32)
        for position in np.argsort(index):  # read in disk order
            out[position] = maps[index[position]]
        return torch.from_numpy(out)

    return {"kappa": gather("kappa_train", pairs["kappa"][pick]), "source": gather("sources_train", pairs["source"][pick]),
            "image": gather(f"images_{part}", pick)}
