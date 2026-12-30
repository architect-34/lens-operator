"""Error caused only by putting the source on the image grid, using the exact ray tracer.

Validation pairs, 16 rays per pixel, after blurring. Writes results/resampling_error.json.
"""

import json
from pathlib import Path

import numpy as np
import torch

from lens_operator.inputs import KAPPA_FOV, SOURCE_FOV, load_pairs, source_on_image_grid
from lens_operator.psf import gaussian_psf
from lens_operator.raytracer import blur, lens
from lens_operator.train import relative_l2

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def main() -> None:
    data = load_pairs("val", 1000)
    psf = gaussian_psf(0.1, KAPPA_FOV / 128, 21).cuda()
    report = {"pairs": 1000}
    for average, name in ((1, "one point per pixel"), (4, "averaged over each pixel")):
        errors = []
        for i in range(0, 1000, 100):
            kappa, source, image = (data[k][i : i + 100].cuda() for k in ("kappa", "source", "image"))
            coarse = source_on_image_grid(source, average=average)
            out = blur(lens(kappa, coarse, KAPPA_FOV, KAPPA_FOV, supersample=4), psf.expand(100, -1, -1), 10)
            errors.append(relative_l2(out, image).cpu())
        e = torch.cat(errors).numpy()
        report[name] = {"mean": float(e.mean()), **{f"p{p}": float(np.percentile(e, p)) for p in (1, 16, 50, 84, 99)}}
    (ROOT / "results" / "resampling_error.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
