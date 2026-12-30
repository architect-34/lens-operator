"""Check that this PyTorch build runs the operations we need on this GPU."""

import json
import platform
from pathlib import Path

import torch


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see a GPU.")
    torch.manual_seed(0)
    x = torch.randn(4, 1, 256, 256)

    # The GPU must agree with the CPU, not merely run without crashing.
    fft_cpu = torch.fft.rfft2(x)
    fft_gpu = torch.fft.rfft2(x.cuda()).cpu()
    fft_error = ((fft_gpu - fft_cpu).abs().max() / fft_cpu.abs().max()).item()

    grads = []
    for device in ("cpu", "cuda"):
        y = x.detach().to(device).requires_grad_()
        weight = torch.ones(1, 1, 3, 3, device=device) / 9
        smooth = torch.nn.functional.conv2d(y, weight, padding=1)
        torch.fft.irfft2(torch.fft.rfft2(smooth) * 0.5).square().sum().backward()
        grads.append(y.grad.cpu())
    grad_error = ((grads[0] - grads[1]).abs().max() / grads[0].abs().max()).item()

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "gpu_architecture": "sm_%d%d" % torch.cuda.get_device_capability(0),
        "build_architectures": torch.cuda.get_arch_list(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "fft_relative_error_vs_cpu": fft_error,
        "gradient_relative_error_vs_cpu": grad_error,
        "passed": fft_error < 1e-5 and grad_error < 1e-5,
    }
    out = Path(__file__).resolve().parents[1] / "results" / "gpu_check.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("GPU and CPU results disagree.")


if __name__ == "__main__":
    main()
