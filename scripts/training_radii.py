"""Einstein radii of all training mass maps. Writes data/einstein_radius_train.npy and a summary."""

import json
from pathlib import Path

import numpy as np
import torch

from lens_operator.einstein import dense_pixel_radius, einstein_radius
from lens_operator.testsets import load

ROOT = Path(__file__).resolve().parents[1]


def both(maps, scale):
    ours, theirs = [], []
    for i in range(0, len(maps), 256):
        k = torch.from_numpy(np.array(maps[i : i + 256])).cuda()
        ours.append(einstein_radius(k, scale).cpu())
        theirs.append(dense_pixel_radius(k, scale).cpu())
    return torch.cat(ours).numpy(), torch.cat(theirs).numpy()


def summary(r):
    return {**{f"p{p}": round(float(np.percentile(r, p)), 4) for p in (0, 1, 16, 50, 84, 99, 100)},
            "fraction_above_2.2": round(float((r > 2.2).mean()), 4),
            "histogram_0_to_3_step_0.25": np.histogram(r, np.arange(0, 3.01, 0.25))[0].tolist()}


def main() -> None:
    test = load()
    scale = test["kappa_fov"] / 128
    ours, theirs = both(np.load(ROOT / "data" / "kappa_train.npy", mmap_mode="r"), scale)
    np.save(ROOT / "data" / "einstein_radius_train.npy", ours)
    t_ours, t_theirs = both(test["kappa"].numpy(), scale)
    report = {"train, mean kappa inside = 1": summary(ours), "train, authors' kappa > 1 definition": summary(theirs),
              "test, mean kappa inside = 1": summary(t_ours), "test, authors' kappa > 1 definition": summary(t_theirs)}
    (ROOT / "results" / "einstein_radii.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
