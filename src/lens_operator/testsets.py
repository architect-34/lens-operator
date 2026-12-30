"""Load the 3,000 published test sets, allowed keys only."""

from pathlib import Path

import h5py
import numpy as np
import torch

PATH = Path(__file__).resolve().parents[2] / "data" / "final_results_likelihood_ewc_optim_lr1e-6_lam2e5.h5"
KEYS = ("kappa", "source", "observation", "psf", "psf_fwhm", "noise_rms")
N_TUNE = 64


def load() -> dict:
    with h5py.File(PATH) as f:
        data = {k: torch.from_numpy(f[k][()].reshape(f[k].shape[:3] if f[k].ndim == 4 else f[k].shape)) for k in KEYS}
        data["kappa_fov"], data["source_fov"] = float(f["kappa_fov"][0]), float(f["source_fov"][0])
    return data


def split() -> tuple[np.ndarray, np.ndarray]:
    """Fixed split: a small part to choose ray-tracer conventions, the rest to check them."""
    order = np.random.default_rng(0).permutation(3000)
    return np.sort(order[:N_TUNE]), np.sort(order[N_TUNE:])
