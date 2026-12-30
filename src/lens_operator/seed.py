"""One place to seed every random number generator."""

import random

import numpy as np
import torch


def seed_everything(seed: int) -> torch.Generator:
    """Seed Python, NumPy and PyTorch, and return a seeded CPU generator.

    Some GPU operations still differ slightly between runs, so same-seed GPU
    runs should agree closely but not always bit for bit.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)
