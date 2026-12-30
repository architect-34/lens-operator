"""Split mass maps and galaxies into train and validation with no known leaks.

- Copies of one map or galaxy always stay on the same side.
- Any map or galaxy that also appears in the 3,000 test sets is dropped.
- Mass maps with Einstein radius above 2.2 arcsec go to a separate set.
Writes results/split.npz (index lists) and results/split_summary.json.
"""

import json
from pathlib import Path

import numpy as np
import torch

from explore_copies import prints
from lens_operator.copies import groups, matches
from lens_operator.testsets import load

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-3
VALIDATION_FRACTION = 0.1
LARGE_RADIUS = 2.2


def aligned_difference(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """Best relative difference between two maps over turns and flips, aligned on their peaks."""
    n, best = a.shape[0], (np.inf, 0)
    ra, ca = np.unravel_index(a.argmax(), a.shape)
    for flip in (False, True):
        for turn in range(4):
            c = np.rot90(b[:, ::-1] if flip else b, turn)
            rc, cc = np.unravel_index(c.argmax(), c.shape)
            dy, dx = rc - ra, cc - ca
            y0, y1, x0, x1 = max(0, -dy), min(n, n - dy), max(0, -dx), min(n, n - dx)
            p, q = a[y0:y1, x0:x1].astype(float), c[y0 + dy : y1 + dy, x0 + dx : x1 + dx].astype(float)
            q = q * (p * q).sum() / (q * q).sum()
            difference = np.linalg.norm(p - q) / np.linalg.norm(p)
            if difference < best[0]:
                best = (float(difference), p.size)
    return best


def main() -> None:
    test = load()
    rng = np.random.default_rng(0)
    radius = np.load(ROOT / "data" / "einstein_radius_train.npy")
    arrays, summary = {}, {"tolerance": TOLERANCE}
    for name, key, half in (("kappa", "kappa", 12), ("sources", "source", 16)):
        maps = np.load(ROOT / "data" / f"{name}_train.npy", mmap_mode="r")
        train, fits = prints(maps, half)
        fits = fits.cpu().numpy()
        held, _ = prints(test[key].numpy(), half)
        label = groups(matches(train, train, TOLERANCE)[1], len(train))
        nearest, cross = matches(held, train, TOLERANCE)
        # Test maps are grouped too: the evaluation bootstraps over these groups.
        test_label = groups(matches(held, held, TOLERANCE)[1], len(held))

        # Pixel-level proof on random matched pairs, and on unmatched ones for contrast.
        pick = cross[rng.choice(len(cross), 200, replace=False)]
        matched = [aligned_difference(test[key][t].numpy(), maps[i]) for t, i in pick]
        others = [rng.choice(np.flatnonzero(label != label[i])) for _, i in pick]
        unmatched = [aligned_difference(test[key][t].numpy(), maps[j])[0] for (t, _), j in zip(pick, others)]

        leaked = np.isin(label, np.unique(label[cross[:, 1]]))
        usable = ~leaked & fits
        names = np.random.default_rng(1).permutation(np.unique(label[usable]))
        in_val = np.isin(label, names[: round(VALIDATION_FRACTION * len(names))])
        large = radius > LARGE_RADIUS if name == "kappa" else np.zeros(len(maps), bool)
        parts = {"train": usable & ~in_val & ~large, "val": usable & in_val & ~large}
        if name == "kappa":
            parts["large"] = usable & large
        for part, mask in parts.items():
            arrays[f"{name}_{part}"] = np.flatnonzero(mask)
        arrays[f"{name}_group"], arrays[f"test_{name}_group"] = label, test_label
        arrays[f"test_{name}_seen_in_training_file"] = nearest < TOLERANCE
        summary[name] = {
            "maps": len(maps), "distinct": int(label.max() + 1),
            "test_maps_also_in_training_file": int((nearest < TOLERANCE).sum()),
            "distinct_in_test": int(test_label.max() + 1), "largest_test_group": int(np.bincount(test_label).max()),
            "matched_pairs_checked": len(matched),
            "matched_worst_pixel_difference": max(m[0] for m in matched),
            "matched_smallest_overlap_pixels": min(m[1] for m in matched),
            "unmatched_best_pixel_difference": min(unmatched),
            "dropped_as_leaked": int(leaked.sum()), "dropped_distinct": len(np.unique(label[leaked])),
            "dropped_window_off_map": int((~fits & ~leaked).sum()),
            "kept": {p: {"maps": int(m.sum()), "distinct": len(np.unique(label[m]))} for p, m in parts.items()}}
    np.savez_compressed(ROOT / "results" / "split.npz", **arrays)
    (ROOT / "results" / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
