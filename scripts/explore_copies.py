"""Distances between fingerprints, to choose a matching tolerance. Writes results/copy_distances.json."""

import json
from pathlib import Path

import numpy as np
import torch

from lens_operator.copies import close_pairs, fingerprint, groups
from lens_operator.testsets import load

ROOT = Path(__file__).resolve().parents[1]
TOLERANCES = (1e-6, 1e-5, 1e-4, 1e-3, 2e-3, 4e-3)


def prints(maps, half):
    out = [fingerprint(torch.from_numpy(np.array(maps[i : i + 1024])).cuda(), half) for i in range(0, len(maps), 1024)]
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


def main() -> None:
    test = load()
    report = {}
    for name, key, half in (("kappa", "kappa", 12), ("sources", "source", 16)):
        train, fits = prints(np.load(ROOT / "data" / f"{name}_train.npy", mmap_mode="r"), half)
        held, held_fits = prints(test[key].numpy(), half)
        nearest, pairs = close_pairs(train, train, max(TOLERANCES))
        cross, cross_pairs = close_pairs(held, train, max(TOLERANCES))
        distance = np.concatenate([((train[p[:, 0]] - train[p[:, 1]]).square().mean(1).sqrt()).cpu().numpy()
                                   for p in np.array_split(pairs, len(pairs) // 1_000_000 + 1)])
        edges = np.logspace(-9, 0, 19)
        table = {}
        for t in TOLERANCES:
            size = np.bincount(groups(pairs[distance < t], len(train)))
            table[f"{t:g}"] = {"train_groups": len(size), "largest": int(size.max()), "median_size": float(np.median(size)),
                               "test_maps_matching_train": int((cross < t).sum())}
        report[name] = {
            "train": len(train), "window_fits_train": int(fits.sum()), "window_fits_test": int(held_fits.sum()),
            "nearest_log10_bins_start": -9, "nearest_log10_bin_width": 0.5,
            "train_nearest_histogram": np.histogram(np.maximum(nearest, 1e-9), edges)[0].tolist(),
            "test_to_train_nearest_histogram": np.histogram(np.maximum(cross, 1e-9), edges)[0].tolist(),
            "by_tolerance": table}
        print(name, json.dumps(report[name], indent=1), flush=True)
    (ROOT / "results" / "copy_distances.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
