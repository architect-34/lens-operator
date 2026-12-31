"""Peak brightness of every training and test galaxy. Writes results/source_peaks.json."""

import json
from pathlib import Path

import numpy as np

from lens_operator.testsets import load

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sources = np.load(ROOT / "data" / "sources_train.npy", mmap_mode="r")
    peaks = np.concatenate([sources[i : i + 500].max((1, 2)) for i in range(0, len(sources), 500)])
    peaks = {"training": peaks[np.load(ROOT / "results" / "split.npz")["sources_train"]], "test": load()["source"].amax((1, 2)).numpy()}
    report = {k: {"galaxies": len(v), "peak_min": float(v.min()), "peak_max": float(v.max())} for k, v in peaks.items()}
    (ROOT / "results" / "source_peaks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
