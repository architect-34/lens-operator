"""Precision, peak GPU memory and speed of the FFT deflection at 128 x 128.

Compares FFT sizes 3N-2 = 382 (used in the repo) and 2N = 256.
Writes results/deflection_benchmark.json.
"""

import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from lens_operator.deflection import deflection

ROOT = Path(__file__).resolve().parents[1]


def deflection_256(kappa, pixel_scale):
    """Same formula with FFT size 2N instead of 3N-2."""
    n = kappa.shape[-1]
    size = 2 * n
    offsets = torch.arange(-(n - 1), n, dtype=kappa.dtype, device=kappa.device) * pixel_scale
    y, x = torch.meshgrid(offsets, offsets, indexing="ij")
    r2 = x**2 + y**2
    r2[n - 1, n - 1] = 1.0
    kappa_ft = torch.fft.rfft2(kappa, s=(size, size))
    out = []
    for kernel in (x / (math.pi * r2), y / (math.pi * r2)):
        full = torch.fft.irfft2(kappa_ft * torch.fft.rfft2(kernel, s=(size, size)), s=(size, size))
        out.append(full[..., n - 1 : 2 * n - 1, n - 1 : 2 * n - 1] * pixel_scale**2)
    return tuple(out)


def difference(a, b):
    return max((p.double().cpu() - q.double().cpu()).abs().max().item() for p, q in zip(a, b))


def measure(function, kappa, scale, grad):
    kappa = kappa.clone().requires_grad_(grad)

    def step():
        with torch.set_grad_enabled(grad):
            ax, ay = function(kappa, scale)
            if grad:
                (ax.square().sum() + ay.square().sum()).backward()

    try:
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(20):
            step()
        torch.cuda.synchronize()
        seconds = (time.perf_counter() - start) / 20
        return {"peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
                "ms_per_batch": round(seconds * 1e3, 3),
                "ms_per_map": round(seconds * 1e3 / len(kappa), 4)}
    except torch.cuda.OutOfMemoryError:
        return "out of memory"
    finally:
        torch.cuda.empty_cache()


def main() -> None:
    pick = np.sort(np.random.default_rng(0).choice(3000, 256, replace=False))
    with h5py.File(ROOT / "data" / "final_results_likelihood_ewc_optim_lr1e-6_lam2e5.h5") as f:
        kappa = torch.from_numpy(f["kappa"][()][pick, ..., 0].copy())
        scale = float(f["kappa_fov"][0]) / 128
    methods = {"3N-2 = 382": deflection, "2N = 256": deflection_256}

    exact = deflection(kappa.double(), scale)
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "maps": len(kappa),
        "pixel_scale_arcsec": scale,
        "largest_deflection_arcsec": max(a.abs().max().item() for a in exact),
        "float64_max_difference_between_fft_sizes_arcsec": difference(deflection_256(kappa.double(), scale), exact),
        "float32_max_error_arcsec": {
            f"{name}, {device}": difference(f(kappa.to(device), scale), exact)
            for name, f in methods.items() for device in ("cpu", "cuda")},
        "gpu_cost": {},
    }
    for name, function in methods.items():
        for grad in (False, True):
            for batch in (16, 32, 64, 128, 256):
                key = f"{name}, {'with gradients' if grad else 'forward only'}, batch {batch}"
                report["gpu_cost"][key] = measure(function, kappa[:batch].cuda(), scale, grad)
    text = json.dumps(report, indent=2)
    (ROOT / "results" / "deflection_benchmark.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
