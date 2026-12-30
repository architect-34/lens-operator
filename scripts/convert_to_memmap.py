"""Convert the two training files to .npy arrays that can be memory-mapped.

    python scripts/convert_to_memmap.py

Reads whole HDF5 chunks in large blocks, because reading one map at a time is
slow. Memory use stays near one block. Output is float32, (count, 128, 128).
"""

import json
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLOCK_BYTES = 512 * 2**20


def find_images(f: h5py.File) -> h5py.Dataset:
    """The one dataset shaped (count, N, N) or (count, N, N, 1)."""
    found = []

    def visit(_, item):
        if isinstance(item, h5py.Dataset) and len(item.shape) in (3, 4):
            if item.shape[1] == item.shape[2] and item.shape[3:] in ((), (1,)):
                found.append(item)

    f.visititems(visit)
    if len(found) != 1:
        raise SystemExit(f"Expected one image dataset, found {[d.name for d in found]}")
    return found[0]


def convert(source: Path, dest: Path, block_bytes: int = BLOCK_BYTES) -> dict:
    part = dest.with_name(dest.name + ".part")
    start = time.perf_counter()
    with h5py.File(source) as f:
        data = find_images(f)
        count, n = data.shape[:2]
        # Whole chunks only, so no chunk is decompressed twice.
        chunk = data.chunks[0] if data.chunks else 1
        block = max(1, block_bytes // (n * n * 4) // chunk) * chunk
        out = np.lib.format.open_memmap(part, mode="w+", dtype=np.float32, shape=(count, n, n))
        low, high, nonfinite = np.inf, -np.inf, 0
        for i in range(0, count, block):
            values = data[i : i + block].reshape(-1, n, n).astype(np.float32)
            out[i : i + block] = values
            low, high = min(low, float(values.min())), max(high, float(values.max()))
            nonfinite += int((~np.isfinite(values)).sum())
            print(f"  {min(i + block, count)} / {count}", flush=True)
        out.flush()
        del out
        # Read a few blocks back from both files before trusting the copy.
        copy = np.load(part, mmap_mode="r")
        for i in {0, (count // 2) // chunk * chunk, (count - 1) // chunk * chunk}:
            j = min(i + min(chunk, 256), count)
            if not np.array_equal(copy[i:j], data[i:j].reshape(-1, n, n).astype(np.float32)):
                raise SystemExit(f"{part} does not match {source} at {i}")
        info = {"source": source.name, "dataset": data.name, "source_dtype": str(data.dtype),
                "shape": [count, n, n], "min": low, "max": high, "nonfinite": nonfinite,
                "seconds": round(time.perf_counter() - start, 1)}
    part.rename(dest)
    return info


def main() -> None:
    files = json.loads((ROOT / "configs" / "data.json").read_text())["files"]
    report_path = ROOT / "results" / "memmap_conversion.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    for key in ("kappa_train", "sources_train"):
        dest = ROOT / "data" / f"{key}.npy"
        if dest.exists():
            print(f"{dest.name}: already converted")
            continue
        report[key] = convert(ROOT / "data" / files[key]["name"], dest)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report[key]))


if __name__ == "__main__":
    main()
