"""Score every trained model on the 3,000 held-out test pairs.

    python scripts/evaluate_test.py EPOCHS SEED [SEED ...]

Definitions: docs/metrics.md. Writes results/test_metrics.npz (every image)
and results/test_metrics.json (summaries).
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from lens_operator.einstein import einstein_radius
from lens_operator.metrics import halo_interval, image_metrics
from lens_operator.psf import gaussian_psf
from lens_operator.raytracer import blur, lens
from lens_operator.testsets import load
from lens_operator.train import build, predict

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs" / "evaluation.json").read_text())
IMAGES = json.loads((ROOT / "configs" / "training_images.json").read_text())
BATCH = 64


def clean_images(kappa: torch.Tensor, source: torch.Tensor, fov: float, source_fov: float) -> torch.Tensor:
    """Exact images with the training blur and rays per pixel, on the CPU."""
    size, k = IMAGES["psf_pixels"], round(IMAGES["rays_per_pixel"] ** 0.5)
    psf = gaussian_psf(IMAGES["psf_fwhm_arcsec"], fov / kappa.shape[-1], size).cuda()
    return torch.cat([blur(lens(a.cuda(), b.cuda(), fov, source_fov, supersample=k), psf.expand(len(a), -1, -1), size // 2).cpu()
                      for a, b in zip(kappa.split(BATCH), source.split(BATCH))])


def load_model(name: str, epochs: int, seed: int):
    state = torch.load(ROOT / "checkpoints" / f"full_{name}_{epochs}ep_seed{seed}.pt", map_location="cuda", weights_only=True)
    if state["epoch"] != epochs:
        raise SystemExit(f"{name} seed {seed} has only finished epoch {state['epoch']}")
    model = build(state["config"]).to("cuda", memory_format=torch.channels_last).eval()
    model.load_state_dict(state["model"])
    return model, state["config"]


def score(predictor, truth: torch.Tensor, fov: float) -> dict[str, np.ndarray]:
    parts = [image_metrics(predictor(slice(i, i + BATCH)), truth[i : i + BATCH].cuda(), fov, CONFIG) for i in range(0, len(truth), BATCH)]
    return {k: torch.cat([p[k] for p in parts]).cpu().numpy() for k in parts[0]}


def summary(values: np.ndarray, groups: np.ndarray) -> dict:
    """values: (seeds, images). Summaries are averaged over seeds; the interval is over halos."""
    values = np.atleast_2d(values)
    mean = np.nanmean(values, 1)
    return {"images": int(np.isfinite(values[0]).sum()), "mean": float(mean.mean()), "mean_per_seed": mean.tolist(),
            "sd_between_seeds": float(mean.std(ddof=1)) if len(mean) > 1 else None,
            "mean_ci95_over_halos": halo_interval(values.mean(0), groups, CONFIG["bootstrap_draws"]),
            "median": float(np.nanmedian(values, 1).mean()), "p99": float(np.nanpercentile(values, 99, axis=1).mean())}


@torch.no_grad()
def main() -> None:
    epochs, seeds = int(sys.argv[1]), [int(s) for s in sys.argv[2:]]
    data = load()
    fov, groups = data["kappa_fov"], np.load(ROOT / "results" / "split.npz")["test_kappa_group"]
    truth = clean_images(data["kappa"], data["source"], fov, data["source_fov"])
    radius = torch.cat([einstein_radius(k.cuda(), fov / 128).cpu() for k in data["kappa"].split(BATCH)]).numpy()
    border, peak = IMAGES["edge_border_pixels"], truth.amax((1, 2))
    inner = truth.clone()
    inner[:, border:-border, border:-border] = 0
    cut = (inner.amax((1, 2)) > IMAGES["max_edge_to_peak"] * peak).numpy()
    faint = (peak < IMAGES["min_peak_brightness"]).numpy()

    train_images = np.load(ROOT / "data" / "images_train.npy", mmap_mode="r")
    total = sum(train_images[i : i + 2048].sum(0, dtype=np.float64) for i in range(0, len(train_images), 2048))
    average = torch.from_numpy((total / len(train_images)).astype(np.float32)).cuda()
    raw = {"average_image": {k: v[None] for k, v in score(lambda s: average.expand(len(truth[s]), -1, -1), truth, fov).items()}}
    for name in ("unet", "fno"):
        runs = [load_model(name, epochs, seed) for seed in seeds]
        scores = [score(lambda s: predict(model, data, config, s), truth, fov) for model, config in runs]
        raw[name] = {k: np.stack([s[k] for s in scores]) for k in scores[0]}

    edges = CONFIG["einstein_radius_edges_arcsec"]
    report = {"epochs": epochs, "seeds": seeds, "images": len(truth), "halo_groups": len(np.unique(groups)), "config": CONFIG,
              "touching_edge": int(cut.sum()), "faint": int(faint.sum()), "nonfinite_truth": int((~torch.isfinite(truth)).sum())}
    for name, m in raw.items():
        report[name] = {k: summary(v, groups) for k, v in m.items() if v.ndim == 2}
        report[name]["absolute_flux"] = summary(np.abs(m["flux"]), groups)
        report[name]["frequency_median"] = np.median(m["frequency"], 1).mean(0).tolist()
        report[name]["power_ratio_median"] = np.median(m["power_ratio"], 1).mean(0).tolist()
        report[name]["l2_by_einstein_radius"] = {f"{a}-{b}": summary(m["l2"][:, (radius >= a) & (radius < b)], groups[(radius >= a) & (radius < b)])
                                                 for a, b in zip(edges, edges[1:])}
        report[name]["l2_away_from_edge"] = summary(m["l2"][:, ~cut], groups[~cut])
        report[name]["l2_touching_edge"] = summary(m["l2"][:, cut], groups[cut])
        report[name]["thin_minus_thick"] = summary(m["thin"] - m["thick"], groups)
    report["fno_minus_unet"] = {}
    for k in ("l2", "arc", "arc_0.05", "arc_0.2", "thin", "thick"):
        f, u = raw["fno"][k], raw["unet"][k]
        d = f.mean(0) - u.mean(0)
        report["fno_minus_unet"][k] = {"mean": float(np.nanmean(d)), "ci95_over_halos": halo_interval(d, groups, CONFIG["bootstrap_draws"]),
                                       "per_seed": np.nanmean(f - u, 1).tolist(), "worst_unet_minus_best_fno": float(np.nanmean(u, 1).max() - np.nanmean(f, 1).min())}
    np.savez_compressed(ROOT / "results" / "test_metrics.npz", einstein_radius=radius, touching_edge=cut, halo_group=groups,
                        **{f"{n}_{k}": v.astype(np.float32) for n, m in raw.items() for k, v in m.items()})
    (ROOT / "results" / "test_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(truth)} images, {report['halo_groups']} halos, {cut.sum()} touch the edge, {faint.sum()} faint")
    for name in raw:
        print(name)
        for k, v in report[name].items():
            if isinstance(v, dict) and "mean" in v:
                print(f"  {k:18s} n={v['images']:4d} mean {v['mean']:.4f} sd {v['sd_between_seeds'] or 0:.4f} ci {np.round(v['mean_ci95_over_halos'], 4)} median {v['median']:.4f} p99 {v['p99']:.4f}  {np.round(v['mean_per_seed'], 4)}")
        for k, v in report[name]["l2_by_einstein_radius"].items():
            print(f"  radius {k:9s} n={v['images']:4d} mean {v['mean']:.4f} sd {v['sd_between_seeds'] or 0:.4f} median {v['median']:.4f} p99 {v['p99']:.4f}")
        print("  frequency", np.round(report[name]["frequency_median"], 3), "\n  power    ", np.round(report[name]["power_ratio_median"], 3))
    print(json.dumps(report["fno_minus_unet"], indent=1))


if __name__ == "__main__":
    main()
