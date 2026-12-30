import numpy as np
import pytest
import torch

from lens_operator.loader import KEYS, DiskPairs, MemoryPairs
from lens_operator.train import fit
from test_training import CONFIG, fake


@pytest.fixture
def both(tmp_path):
    """The same 12 pairs in memory and scattered through larger files on disk."""
    data, rng = fake(12), np.random.default_rng(0)
    files, rows = {}, {}
    for k in KEYS:
        rows[k] = rng.permutation(20)[:12]
        stored = np.full((20, 16, 16), np.nan, np.float32)
        stored[rows[k]] = data[k].numpy()
        files[k] = tmp_path / f"{k}.npy"
        np.save(files[k], stored)
    return MemoryPairs(data), DiskPairs(files, rows, threads=3, ahead=2)


def test_same_batches_in_the_same_order(both):
    memory, disk = both
    indices = torch.randperm(12).split(5)
    batches = list(zip(memory.batches(indices), disk.batches(indices), strict=True))
    assert len(batches) == 3
    for a, b in batches:
        assert all(torch.equal(a[k], b[k]) for k in KEYS)


def test_training_from_disk_matches_training_from_memory(both):
    memory, disk = both
    a, _, _ = fit(CONFIG, memory, fake(4), "cpu", report_every=4)
    b, _, _ = fit(CONFIG, disk, fake(4), "cpu", report_every=4)
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.equal(p, q)


def test_a_failed_read_is_reported(both):
    _, disk = both
    disk.rows["kappa"] = np.full(12, 500)
    with pytest.raises(OSError, match="short read"):
        list(disk.batches([torch.arange(4)]))
