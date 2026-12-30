import h5py
import numpy as np
import pytest

from convert_to_memmap import convert


@pytest.mark.parametrize("shape, chunks", [((25, 8, 8), None), ((25, 8, 8, 1), (4, 8, 8, 1))])
def test_copy_is_exact(tmp_path, shape, chunks):
    data = np.random.default_rng(0).random(shape, dtype=np.float32)
    with h5py.File(tmp_path / "in.h5", "w") as f:
        f.create_dataset("maps", data=data, chunks=chunks)
        f.create_dataset("other", data=np.zeros(25))
    info = convert(tmp_path / "in.h5", tmp_path / "out.npy", block_bytes=10 * 8 * 8 * 4)
    out = np.load(tmp_path / "out.npy", mmap_mode="r")
    assert np.array_equal(out, data.reshape(25, 8, 8))
    assert info["max"] == data.max() and info["nonfinite"] == 0


def test_refuses_ambiguous_file(tmp_path):
    with h5py.File(tmp_path / "in.h5", "w") as f:
        f["a"] = np.zeros((2, 4, 4))
        f["b"] = np.zeros((2, 4, 4))
    with pytest.raises(SystemExit, match="one image dataset"):
        convert(tmp_path / "in.h5", tmp_path / "out.npy")
