"""Find which grid and PSF-centre conventions reproduce the published images.

Uses only the 64 tuning samples. Writes results/convention_search.json.
"""

import itertools
import json
from pathlib import Path

import torch

from lens_operator.raytracer import blur, lens
from lens_operator.testsets import load, split

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    data = load()
    tune, _ = split()
    kappa, source, obs, psf = (data[k][tune].cuda().double() for k in ("kappa", "source", "observation", "psf"))
    rms = data["noise_rms"][tune].cuda().double()[:, None, None]
    rows = []
    for edges, k in itertools.product((False, True), (1, 4)):
        sharp = lens(kappa, source, data["kappa_fov"], data["source_fov"], edges, k)
        for centre in (9, 10):
            model = blur(sharp, psf, centre)
            z2 = ((obs - model) / rms) ** 2
            arc = model > 3 * rms
            chi2 = z2.mean((1, 2))
            arc_chi2 = (z2 * arc).sum((1, 2)) / arc.sum((1, 2))
            rows.append({"pixel_centres_on_field_edges": edges, "rays_per_pixel": k * k, "psf_centre": centre,
                         "chi2_median": chi2.median().item(), "chi2_max": chi2.max().item(),
                         "arc_chi2_median": arc_chi2.median().item(), "arc_chi2_max": arc_chi2.max().item()})
    rows.sort(key=lambda r: r["arc_chi2_median"])
    (ROOT / "results" / "convention_search.json").write_text(json.dumps(
        {"samples": tune.tolist(), "arc_pixels": "noise-free model above 3 x noise_rms", "results": rows}, indent=2) + "\n")
    for r in rows:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
