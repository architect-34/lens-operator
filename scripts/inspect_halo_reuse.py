"""How many distinct halos do the 3,000 test sets contain?

Rescaling multiplies a mass map by a constant, and flips or 90 degree turns
reorder its pixels. The sorted pixel values divided by their mean are
unchanged by all of these, so copies of one projected halo should coincide.
Other changes (shifts, arbitrary rotations, new projections) are not caught.
Writes results/test_sets_halo_reuse.json.
"""

import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with h5py.File(ROOT / "data" / "final_results_likelihood_ewc_optim_lr1e-6_lam2e5.h5") as f:
        kappa = f["kappa"][()].reshape(3000, -1).astype(np.float64)
    kappa.sort(axis=1)
    kappa /= kappa.mean(axis=1, keepdims=True)
    # 128 evenly spaced order statistics, in logs so all of them count equally.
    features = np.log(kappa[:, 64::128])
    tree = cKDTree(features)
    nearest = tree.query(features, k=2)[0][:, 1] / np.sqrt(features.shape[1])

    report = {"nearest_neighbour_rms_log_difference_percentiles": {
        str(p): float(np.percentile(nearest, p)) for p in (0, 5, 10, 25, 50, 75, 90, 95, 100)}}
    for tolerance in (1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2):
        pairs = tree.query_pairs(tolerance * np.sqrt(features.shape[1]), output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(3000, 3000))
        count, label = connected_components(graph, directed=False)
        sizes = np.bincount(label)
        report[f"tolerance_{tolerance:g}"] = {
            "groups": int(count), "largest_group": int(sizes.max()), "median_group": float(np.median(sizes))}
    text = json.dumps(report, indent=2)
    (ROOT / "results" / "test_sets_halo_reuse.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
