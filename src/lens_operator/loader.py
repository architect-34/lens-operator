"""Feed training batches from memory or straight from disk.

The full training set does not fit in memory. Both loaders give the same
batches in the same order, so switching between them does not change training.
"""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from lens_operator.inputs import ROOT

KEYS = ("kappa", "source", "image")


class MemoryPairs:
    def __init__(self, data: dict):
        self.data = data

    def __len__(self) -> int:
        return len(self.data["image"])

    def batch(self, index: torch.Tensor) -> dict:
        return {k: self.data[k][index] for k in KEYS}

    def batches(self, indices):
        return map(self.batch, indices)


class DiskPairs:
    """Reads single maps from .npy files with a few background threads."""

    def __init__(self, files: dict[str, Path], rows: dict[str, np.ndarray], threads: int = 4, ahead: int = 8):
        self.rows, self.threads, self.ahead = rows, threads, ahead
        self.files, self.shape, self.offset = {}, {}, {}
        for k in KEYS:
            maps = np.load(files[k], mmap_mode="r")
            if maps.dtype != np.float32 or not maps.flags.c_contiguous:
                raise ValueError(f"{files[k]} must be a C-ordered float32 array")
            if len(rows[k]) != len(rows["image"]) or rows[k].max() >= len(maps) or rows[k].min() < 0:
                raise ValueError(f"rows for {k} do not fit {files[k]}")
            self.shape[k], self.offset[k] = maps.shape[1:], maps.offset
            self.files[k] = os.open(files[k], os.O_RDONLY)

    def __len__(self) -> int:
        return len(self.rows["image"])

    def batch(self, index: torch.Tensor) -> dict:
        out = {}
        for k in KEYS:
            maps = np.empty((len(index), *self.shape[k]), np.float32)
            size = maps[0].nbytes
            for place, row in enumerate(self.rows[k][index.numpy()]):
                # Unlike a memory map, preadv lets other threads run while it waits.
                if os.preadv(self.files[k], [maps[place].data.cast("B")], self.offset[k] + int(row) * size) != size:
                    raise OSError(f"short read of {k} row {row}")
            # Not pinned: two long runs under WSL died with "CUDA error: unknown
            # error" while these threads were pinning memory, and it saves little.
            out[k] = torch.from_numpy(maps)
        return out

    def batches(self, indices):
        """Yield batches in order, preparing a few in advance."""
        with ThreadPoolExecutor(self.threads) as pool:
            waiting, indices = deque(), iter(indices)
            for index in indices:
                waiting.append(pool.submit(self.batch, index))
                if len(waiting) >= self.ahead:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()


def training_pairs_on_disk() -> DiskPairs:
    pairs = np.load(ROOT / "data" / "pairs_train.npz")
    files = {"kappa": ROOT / "data" / "kappa_train.npy", "source": ROOT / "data" / "sources_train.npy", "image": ROOT / "data" / "images_train.npy"}
    return DiskPairs(files, {"kappa": pairs["kappa"], "source": pairs["source"], "image": np.arange(len(pairs["kappa"]))})
