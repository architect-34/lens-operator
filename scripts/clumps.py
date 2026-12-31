"""Do the networks see small clumps of mass? Design: docs/metrics.md.

    python scripts/clumps.py 16|32 EPOCHS SEED [SEED ...]

The first argument is the networks' numerical precision in bits. Rounding at 16
bits is as large as the effect of the lightest clumps, so use the 32-bit result.
Writes results/clumps_<bits>bit.json and .npz.
"""

import json
import sys

import numpy as np
import torch

from evaluate_test import CONFIG as METRICS, ROOT, clean_images, load_model
from lens_operator.inputs import KAPPA_FOV, SOURCE_FOV
from lens_operator.metrics import halo_interval
from lens_operator.profiles import critical_mass_per_arcsec2, elliptical_isothermal, truncated_clump
from lens_operator.raytracer import pixel_grid
from lens_operator.testsets import load
from lens_operator.train import predict

CONFIG = json.loads((ROOT / "configs" / "clumps.json").read_text())
SCALE = KAPPA_FOV / 128


def in_parts(function, *tensors, size=50) -> torch.Tensor:
    return torch.cat([function(*(t[i : i + size].cuda() for t in tensors)).float().cpu() for i in range(0, len(tensors[0]), size)])


def norm(image: torch.Tensor, mask=1) -> np.ndarray:
    return (image * mask).flatten(1).norm(dim=1).numpy()


@torch.no_grad()
def main() -> None:
    bits, epochs, seeds, count = int(sys.argv[1]), int(sys.argv[2]), [int(s) for s in sys.argv[3:]], CONFIG["lenses"]
    rng = np.random.default_rng(CONFIG["seed"])
    draw = lambda low, high: torch.from_numpy(rng.uniform(low, high, count))
    radius, ratio, angle = draw(*CONFIG["einstein_radius_range_arcsec"]), draw(*CONFIG["axis_ratio_range"]), draw(0, np.pi)
    smooth = in_parts(lambda *v: elliptical_isothermal(*v, 128, KAPPA_FOV), radius, ratio, angle)
    galaxies = np.load(ROOT / "data" / "sources_train.npy", mmap_mode="r")
    source = torch.from_numpy(np.stack([galaxies[i] for i in rng.choice(np.load(ROOT / "results" / "split.npz")["sources_val"], count, replace=False)]))
    render = lambda kappa: clean_images(kappa, source, KAPPA_FOV, SOURCE_FOV)
    t0 = render(smooth)

    x, y = pixel_grid(128, KAPPA_FOV, dtype=torch.float64)
    bright = (t0 > CONFIG["position_min_fraction_of_peak"] * t0.amax((1, 2), keepdim=True)).flatten(1).numpy()
    spot = np.array([rng.choice(np.flatnonzero(row)) for row in bright])
    jitter = [torch.from_numpy(rng.uniform(-0.5, 0.5, count)) * SCALE for _ in range(2)]
    cx, cy = x.flatten()[spot] + jitter[0], y.flatten()[spot] + jitter[1]
    near = ((x - cx[:, None, None]) ** 2 + (y - cy[:, None, None]) ** 2).sqrt() < CONFIG["near_clump_arcsec"]

    unit = critical_mass_per_arcsec2(CONFIG["assumed_lens_redshift"], CONFIG["assumed_source_redshift"], CONFIG["hubble_km_s_mpc"], CONFIG["omega_matter"])
    noise = float(load()["noise_rms"].median())
    maps, images, report = {}, {}, {"bits": bits, "epochs": epochs, "seeds": seeds, "config": CONFIG, "solar_masses_per_unit": unit, "noise_rms": noise, "clumps": {}}
    for mass in CONFIG["clump_masses_msun"]:
        # mass / unit = pi b a with a = sqrt(b radius)
        b = (mass / unit / (np.pi * radius.sqrt())) ** (2 / 3)
        maps[mass] = smooth + in_parts(lambda *v: truncated_clump(v[0], v[1], v[2:], 128, KAPPA_FOV), b, (b * radius).sqrt(), cx, cy)
        images[mass] = render(maps[mass])
        dt = images[mass] - t0
        report["clumps"][f"{mass:.0e}"] = {"median_strength_arcsec": float(b.median()), "effect": float((norm(dt) / norm(t0)).mean()), "effect_median": float(np.median(norm(dt) / norm(t0))),
                                          "effect_near": float((norm(dt, near) / norm(t0, near)).mean()), "effect_sigma_median": float(np.median(norm(dt) / noise))}
    raw = {"radius": radius.numpy(), "x": cx.numpy(), "y": cy.numpy()}
    for name in ("unet", "fno"):
        runs = [load_model(name, epochs, s) for s in seeds]
        run = lambda m, c, kappa: torch.cat([predict(m, {"kappa": kappa, "source": source}, c, slice(i, i + 64), full_precision=bits == 32).cpu() for i in range(0, count, 64)])
        p0 = [run(m, c, smooth) for m, c in runs]
        report[name] = {"error": [float((norm(p - t0) / norm(t0)).mean()) for p in p0], "error_near": [float((norm(p - t0, near) / norm(t0, near)).mean()) for p in p0],
                        "error_sigma_median": [float(np.median(norm(p - t0) / noise)) for p in p0], "clumps": {}}
        print(name, {k: np.round(v, 4).tolist() for k, v in report[name].items() if k != "clumps"})
        for mass in maps:
            dt = images[mass] - t0
            dp = [run(m, c, maps[mass]) - p for (m, c), p in zip(runs, p0)]
            response = np.stack([norm(d - dt) / norm(dt) for d in dp])
            strength = np.stack([((d * dt).sum((1, 2)) / (dt * dt).sum((1, 2))).numpy() for d in dp])
            larger = np.stack([norm(dt) > norm(p - t0) for p in p0])
            larger_near = np.stack([norm(dt, near) > norm(p - t0, near) for p in p0])
            raw |= {f"{name}_{mass:.0e}_response_error": response, f"{name}_{mass:.0e}_strength": strength}
            row = report[name]["clumps"][f"{mass:.0e}"] = {
                "response_error_median": float(np.median(response, 1).mean()), "response_error_median_per_seed": np.median(response, 1).tolist(),
                "response_error_median_ci95": halo_interval(response.mean(0), np.arange(count), 2000, "median"),
                "response_strength_median": float(np.median(strength, 1).mean()), "response_strength_median_per_seed": np.median(strength, 1).tolist(),
                "fraction_effect_above_error": float(larger.mean()), "fraction_effect_above_error_near": float(larger_near.mean()),
                "fraction_better_than_no_response": float((response < 1).mean())}
            e = report["clumps"][f"{mass:.0e}"]
            print(f"  {mass:.0e} effect {e['effect']:.4f} near {e['effect_near']:.4f} sigma {e['effect_sigma_median']:.1f} b {e['median_strength_arcsec']:.4f} |", {k: np.round(v, 3).tolist() for k, v in row.items()}, flush=True)
    np.savez_compressed(ROOT / "results" / f"clumps_{bits}bit.npz", **raw)
    (ROOT / "results" / f"clumps_{bits}bit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
