"""Time the exact ray tracer and both networks on the GPU. Rules: docs/metrics.md.

    python scripts/speed.py EPOCHS RUN

RUN is a label (1, 2, ...) so a repeat in a fresh process can be compared.
Writes results/speed_run<RUN>.json.
"""

import json
import random
import statistics
import sys
import time

import numpy as np
import torch

from evaluate_test import IMAGES, ROOT, clean_images, load_model
from lens_operator.fast import FastRayTracer
from lens_operator.psf import gaussian_psf
from lens_operator.raytracer import blur, lens
from lens_operator.testsets import load
from lens_operator.train import predict, relative_l2

BATCHES, PASSES, WARM, BLOCK, BLOCKS = (1, 8, 32, 128), 3, 0.5, 0.2, 3
SEEDS = (0, 1, 2)


def with_tf32(model, data, config):
    """No 16-bit mode, but PyTorch's default rounding in convolutions."""
    from lens_operator.inputs import network_input
    x = network_input(data["kappa"], data["source"], config["source_input"], config["log_mean"], config["log_std"])
    return model(x.to(memory_format=torch.channels_last))


def methods(epochs: int, data: dict) -> dict:
    """name -> list of functions (kappa, source) -> image; one per training seed for networks."""
    fov, source_fov, size = data["kappa_fov"], data["source_fov"], IMAGES["psf_pixels"]
    psf = gaussian_psf(IMAGES["psf_fwhm_arcsec"], fov / 128, size).cuda().reshape(size, size)

    def plain(kappa, source):
        return blur(lens(kappa, source, fov, source_fov, supersample=4), psf.expand(len(kappa), -1, -1), size // 2)

    out = {"exact, plain, 16 rays": [plain]}
    for k in (4, 2, 1):
        out[f"exact, tuned, {k * k} ray{'s' if k > 1 else ''}"] = [FastRayTracer(128, fov, source_fov, psf, k, "cuda")]
    for name in ("unet", "fno"):
        loaded = [load_model(name, epochs, s) for s in SEEDS]
        out[f"{name}, 16-bit"] = [lambda k, s, m=m, c=c: predict(m, {"kappa": k, "source": s}, c) for m, c in loaded]
        out[f"{name}, 32-bit with TF32"] = [lambda k, s, m=m, c=c: with_tf32(m, {"kappa": k, "source": s}, c) for m, c in loaded]
        out[f"{name}, full 32-bit"] = [lambda k, s, m=m, c=c: predict(m, {"kappa": k, "source": s}, c, full_precision=True) for m, c in loaded]
    return out


def timed(function, seconds: float) -> float:
    """Seconds per call, averaged over at least `seconds` of work."""
    calls, step = 0, 1
    torch.cuda.synchronize()
    start = time.perf_counter()
    while True:
        for _ in range(step):
            function()
        torch.cuda.synchronize()
        calls += step
        spent = time.perf_counter() - start
        if spent >= seconds:
            return spent / calls
        step = max(1, min(1000, int((seconds - spent) / (spent / calls)) + 1))


@torch.no_grad()
def main() -> None:
    epochs, run = int(sys.argv[1]), sys.argv[2]
    data = load()
    pick = torch.from_numpy(np.sort(np.random.default_rng(0).permutation(3000)[:500]))  # as in precision_check.py
    kappa, source = data["kappa"][pick], data["source"][pick]
    truth = clean_images(kappa, source, data["kappa_fov"], data["source_fov"])
    kappa, source, table = kappa.cuda(), source.cuda(), methods(epochs, data)

    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "passes": PASSES, "blocks_per_pass": BLOCKS, "error_pairs": 500, "methods": {}}
    for name, functions in table.items():
        error = [relative_l2(torch.cat([f(k, s).cpu() for k, s in zip(kappa.split(50), source.split(50))]), truth) for f in functions]
        report["methods"][name] = {"error_mean": statistics.mean(e.mean().item() for e in error), "error_median": statistics.mean(e.median().item() for e in error), "batches": {}}

    jobs, samples = [(name, b) for name in table for b in BATCHES], {}
    for i in range(PASSES):  # a new random order each pass, so heat does not favour anyone
        random.Random(i).shuffle(jobs)
        for name, b in jobs:
            k, s, f = kappa[:b], source[:b], table[name][0]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            timed(lambda: f(k, s), WARM)
            samples.setdefault((name, b), []).extend(1e3 * timed(lambda: f(k, s), BLOCK) / b for _ in range(BLOCKS))
            report["methods"][name]["batches"][str(b)] = {"peak_extra_mib": round((torch.cuda.max_memory_allocated() - base) / 2**20)}
    for (name, b), values in samples.items():
        report["methods"][name]["batches"][str(b)] |= {"ms_per_image": statistics.median(values), "lowest": min(values), "highest": max(values)}
    (ROOT / "results" / f"speed_run{run}.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, m in report["methods"].items():
        print(f"{name:26s} error {100 * m['error_mean']:6.2f}% med {100 * m['error_median']:6.2f}%", *(f"| {b}: {v['ms_per_image']:.3f} ({v['lowest']:.3f}-{v['highest']:.3f}) {v['peak_extra_mib']}M" for b, v in m["batches"].items()))


if __name__ == "__main__":
    main()
