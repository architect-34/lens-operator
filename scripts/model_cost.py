"""Size, memory, compute and time of each model. Writes results/model_cost.json."""

import json
import math
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from lens_operator.train import build, count_parameters, make_optimiser

ROOT = Path(__file__).resolve().parents[1]
BATCH = 16


def fft_flops(config: dict) -> float:
    """Textbook 2.5 N log2 N per real 2D FFT; the PyTorch counter leaves FFTs out."""
    if config["model"] != "fno":
        return 0.0
    pixels = (128 + config["padding"]) ** 2
    return config["layers"] * 2 * config["width"] * 2.5 * pixels * math.log2(pixels)


def main() -> None:
    report = {"gpu": torch.cuda.get_device_name(0), "batch": BATCH, "precision": "bfloat16 autocast (FFTs in float32)"}
    x = torch.rand(BATCH, 4, 128, 128, device="cuda").to(memory_format=torch.channels_last)
    for name, config in json.loads((ROOT / "configs" / "models.json").read_text()).items():
        torch.cuda.empty_cache()
        model = build(config).cuda().to(memory_format=torch.channels_last)
        optimiser = make_optimiser(model, 1e-4, 1e-4)
        with FlopCounterMode(display=False) as counter, torch.no_grad():
            model(x[:1])
        result = {"parameters": count_parameters(model), "gflop_per_image_layers": counter.get_total_flops() / 1e9,
                  "gflop_per_image_ffts_estimated": fft_flops(config) / 1e9}

        def forward():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(x)

        def inference():
            with torch.no_grad():
                forward()

        def training():
            forward().float().square().mean().backward()
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)

        for label, step in (("inference", inference), ("training", training)):
            for _ in range(20):
                step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(100):
                step()
            torch.cuda.synchronize()
            result[f"{label}_ms_per_batch"] = 10 * (time.perf_counter() - start)
            result[f"{label}_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        report[name] = result
        del model, optimiser
    (ROOT / "results" / "model_cost.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
