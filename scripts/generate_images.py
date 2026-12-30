"""Make clean lensed images from random mass and galaxy pairs.

Every kept mass map is used once, with a galaxy from the same side of the
split. The held-out large lenses use validation galaxies. Rejection limits
were fixed in configs/training_images.json before looking at any image.
Writes data/images_<part>.npy, data/pairs_<part>.npz, results/training_images.json.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from lens_operator.psf import gaussian_psf
from lens_operator.raytracer import blur, lens
from lens_operator.testsets import load

ROOT = Path(__file__).resolve().parents[1]
BATCH = 128


@torch.no_grad()
def main() -> None:
    config = json.loads((ROOT / "configs" / "training_images.json").read_text())
    split = np.load(ROOT / "results" / "split.npz")
    kappa = np.load(ROOT / "data" / "kappa_train.npy", mmap_mode="r")
    sources = np.load(ROOT / "data" / "sources_train.npy", mmap_mode="r")
    test = load()
    fov, source_fov, n = test["kappa_fov"], test["source_fov"], 128
    del test
    size, border = config["psf_pixels"], config["edge_border_pixels"]
    psf = gaussian_psf(config["psf_fwhm_arcsec"], fov / n, size).cuda()
    k = round(config["rays_per_pixel"] ** 0.5)
    rng = np.random.default_rng(config["seed"])
    report = {"config": config, "kappa_fov": fov, "source_fov": source_fov,
              "psf_fwhm_pixels": config["psf_fwhm_arcsec"] * n / fov}
    for part, galaxies in (("train", "train"), ("val", "val"), ("large", "val")):
        start = time.perf_counter()
        ki = split[f"kappa_{part}"]
        si = rng.choice(split[f"sources_{galaxies}"], len(ki), replace=False)
        path = ROOT / "data" / f"images_{part}.npy"
        rendered = np.lib.format.open_memmap(path.with_suffix(".tmp"), mode="w+", dtype=np.float32, shape=(len(ki), n, n))
        peak, edge, flux = (np.empty(len(ki), np.float32) for _ in range(3))
        count = 0
        for i in range(0, len(ki), BATCH):
            a, b = (torch.from_numpy(np.stack([m[j] for j in index[i : i + BATCH]])).cuda()
                    for m, index in ((kappa, ki), (sources, si)))
            image = blur(lens(a, b, fov, source_fov, supersample=k), psf.expand(len(a), -1, -1), size // 2)
            inner = image.clone()
            inner[:, border:-border, border:-border] = 0
            s = slice(i, i + len(a))
            peak[s], edge[s] = image.amax((1, 2)).cpu(), inner.amax((1, 2)).cpu()
            flux[s] = image.sum((1, 2)).cpu()
            keep = (peak[s] >= config["min_peak_brightness"]) & (edge[s] <= config["max_edge_to_peak"] * peak[s])
            kept = image.cpu().numpy()[keep]
            rendered[count : count + len(kept)] = kept
            count += len(kept)
        faint = peak < config["min_peak_brightness"]
        cut = edge > config["max_edge_to_peak"] * peak
        keep = ~faint & ~cut
        out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(count, n, n))
        for i in range(0, count, 4096):
            out[i : min(i + 4096, count)] = rendered[i : min(i + 4096, count)]
        out.flush()
        del rendered
        path.with_suffix(".tmp").unlink()
        np.savez_compressed(ROOT / "data" / f"pairs_{part}.npz", kappa=ki[keep], source=si[keep],
                            rejected_kappa=ki[~keep], rejected_source=si[~keep], rejected_faint=faint[~keep], rejected_cut=cut[~keep])
        report[part] = {"pairs": len(ki), "rejected_faint": int(faint.sum()), "rejected_cut_by_edge": int(cut.sum()),
                        "rejected_both": int((faint & cut).sum()), "kept": count,
                        "distinct_mass_maps_kept": len(np.unique(split["kappa_group"][ki[keep]])),
                        "peak_median": float(np.median(peak[keep])), "flux_median": float(np.median(flux[keep])),
                        "nonfinite": int((~np.isfinite(flux)).sum()), "seconds": round(time.perf_counter() - start, 1)}
        print(part, json.dumps(report[part]), flush=True)
    (ROOT / "results" / "training_images.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
