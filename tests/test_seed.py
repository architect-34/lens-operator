import random

import numpy as np
import torch

from lens_operator.seed import seed_everything


def draw(seed):
    generator = seed_everything(seed)
    return (random.random(), np.random.rand(), torch.rand(1).item(),
            torch.rand(1, generator=generator).item())


def test_same_seed_repeats_and_new_seed_differs():
    assert draw(1) == draw(1)
    assert all(a != b for a, b in zip(draw(1), draw(2)))
