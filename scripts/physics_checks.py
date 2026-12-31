"""Do the networks obey two exact rules of lensing? Definitions: docs/metrics.md.

    python scripts/physics_checks.py EPOCHS SEED [SEED ...]

Writes results/physics_checks.json.
"""

import json
import sys

import numpy as np
import torch

from evaluate_test import CONFIG, ROOT, clean_images, load_model
from lens_operator.metrics import halo_interval
from lens_operator.testsets import load
from lens_operator.train import predict, relative_l2

COUNT, BATCH = 1000, 64


def turn(image: torch.Tensor, quarter_turns: int) -> torch.Tensor:
    return torch.rot90(image, quarter_turns, (1, 2))


# name: (change to the mass map, change to the galaxy, change expected in the image)
CHECKS = {"brightness x0.5": (lambda k: k, lambda s: 0.5 * s, lambda i: 0.5 * i),
          "brightness x2": (lambda k: k, lambda s: 2 * s, lambda i: 2 * i),
          **{f"turn {90 * q}": ((lambda x, q=q: turn(x, q)),) * 3 for q in (1, 2, 3)}}


@torch.no_grad()
def main() -> None:
    epochs, seeds = int(sys.argv[1]), [int(s) for s in sys.argv[2:]]
    data = load()
    pick = torch.from_numpy(np.sort(np.random.default_rng(0).permutation(3000)[:COUNT]))
    groups = np.load(ROOT / "results" / "split.npz")["test_kappa_group"][pick.numpy()]
    kappa, source, fov, source_fov = data["kappa"][pick], data["source"][pick], data["kappa_fov"], data["source_fov"]
    del data
    truth = clean_images(kappa, source, fov, source_fov)

    def network(model, config):
        return lambda k, s: torch.cat([predict(model, {"kappa": a, "source": b}, config).cpu() for a, b in zip(k.split(BATCH), s.split(BATCH))])

    runs = {"exact": [lambda k, s: clean_images(k, s, fov, source_fov)],
            **{n: [network(*load_model(n, epochs, seed)) for seed in seeds] for n in ("unet", "fno")}}
    report = {"epochs": epochs, "seeds": seeds, "pairs": COUNT, "models": {}}
    for name, functions in runs.items():
        before = [f(kappa, source) for f in functions]
        original = np.stack([relative_l2(b, truth).numpy() for b in before])
        row = report["models"][name] = {"error_unchanged": original.mean(1).tolist(), "checks": {}}
        print(f"{name}: unchanged error {original.mean():.4f}")
        for check, (change_kappa, change_source, change_image) in CHECKS.items():
            after = [f(change_kappa(kappa), change_source(source)) for f in functions]
            violation = np.stack([relative_l2(a, change_image(b)).numpy() for a, b in zip(after, before)])
            error = np.stack([relative_l2(a, change_image(truth)).numpy() for a in after])
            light = np.stack([(a.sum((1, 2)) / b.sum((1, 2))).numpy() for a, b in zip(after, before)])
            row["checks"][check] = {"violation_mean": float(violation.mean()), "violation_per_seed": violation.mean(1).tolist(),
                                    "violation_ci95_over_halos": halo_interval(violation.mean(0), groups, CONFIG["bootstrap_draws"]),
                                    "violation_median": float(np.median(violation, 1).mean()), "violation_p99": float(np.percentile(violation, 99, axis=1).mean()),
                                    "error_mean": float(error.mean()), "error_per_seed": error.mean(1).tolist(),
                                    "total_light_ratio_median": float(np.median(light, 1).mean())}
            c = row["checks"][check]
            print(f"  {check:16s} violation {c['violation_mean']:.2e} {np.round(c['violation_per_seed'], 4)} median {c['violation_median']:.4f} p99 {c['violation_p99']:.4f}"
                  f" | error {c['error_mean']:.4f} {np.round(c['error_per_seed'], 4)} | light x{c['total_light_ratio_median']:.4f}", flush=True)
    (ROOT / "results" / "physics_checks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
