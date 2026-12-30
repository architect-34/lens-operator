"""Fit small global shifts and scales to learn how the published images were made.

One set of numbers is shared by all 64 tuning samples, so these describe a
convention, not individual lenses. Writes results/geometry_diagnosis.json.
"""

import json
import math
from pathlib import Path

import torch

from lens_operator.deflection import deflection
from lens_operator.raytracer import pixel_grid, sample
from lens_operator.testsets import load, split

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("theta_scale", "alpha_scale", "source_shift_x_px", "source_shift_y_px", "image_shift_x_px", "image_shift_y_px")


def main() -> None:
    data = load()
    tune, _ = split()
    kappa, source, obs, psf = (data[k][tune].cuda().double() for k in ("kappa", "source", "observation", "psf"))
    rms = data["noise_rms"][tune].cuda().double()[:, None, None]
    fov, source_fov = data["kappa_fov"], data["source_fov"]
    n, m, size = 128, 20, 148
    ax, ay = deflection(kappa, fov / n)
    x, y = pixel_grid(n, fov, dtype=torch.float64, device="cuda")
    psf_ft = torch.fft.rfft2(psf, s=(size, size))
    fy = torch.fft.fftfreq(size, dtype=torch.float64, device="cuda")[:, None]
    fx = torch.fft.rfftfreq(size, dtype=torch.float64, device="cuda")[None]

    def model(p):
        t, a, sx, sy, ix, iy = p
        step = source_fov / n
        sharp = sample(source, t * x - a * ax + sx * step, t * y - a * ay + sy * step, source_fov)
        # Image shift is measured from a PSF centred on index 10.
        phase = torch.exp(-2j * math.pi * (fx * ix + fy * iy))
        full = torch.fft.irfft2(torch.fft.rfft2(sharp, s=(size, size)) * psf_ft * phase, s=(size, size))
        return full[:, 10 : 10 + n, 10 : 10 + n]

    def chi2(p):
        return (((obs - model(p)) / rms) ** 2).mean((1, 2))

    def fit(free):
        base = torch.tensor([1.0, 1, 0, 0, 0, 0], dtype=torch.float64, device="cuda")
        unit = torch.tensor([0.01, 0.01, 1, 1, 1, 1], dtype=torch.float64, device="cuda")
        mask = torch.tensor([name in free for name in NAMES], device="cuda")
        q = torch.zeros(6, dtype=torch.float64, device="cuda", requires_grad=True)
        opt = torch.optim.LBFGS([q], max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = chi2(base + unit * mask * q).mean()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            p = base + unit * mask * q
            c = chi2(p)
            arc = model(p) > 3 * rms
            z2 = ((obs - model(p)) / rms) ** 2
            arc_c = (z2 * arc).sum((1, 2)) / arc.sum((1, 2))
        return {"parameters": dict(zip(NAMES, p.tolist())), "chi2_mean": c.mean().item(), "chi2_median": c.median().item(),
                "chi2_max": c.max().item(), "arc_chi2_median": arc_c.median().item(), "arc_chi2_max": arc_c.max().item()}

    trials = {"nothing free": (), "scales": NAMES[:2], "source shift": NAMES[2:4], "image shift": NAMES[4:], "all": NAMES}
    report = {}
    for name, free in trials.items():
        report[name] = fit(free)
        print(name, json.dumps(report[name], indent=1), flush=True)
    (ROOT / "results" / "geometry_diagnosis.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
