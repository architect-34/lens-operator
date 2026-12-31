"""Small resumable training loop shared by all models."""

import math
import time
from pathlib import Path

import torch

from lens_operator.fno import FNO
from lens_operator.inputs import network_input
from lens_operator.loader import MemoryPairs
from lens_operator.seed import seed_everything
from lens_operator.unet import UNet


def relative_l2(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """||prediction - target|| / ||target|| for each image."""
    return (prediction - target).flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1)


def build(config: dict) -> torch.nn.Module:
    if config["model"] == "unet":
        return UNet(width=config["width"], levels=config["levels"])
    if config["model"] == "fno":
        return FNO(width=config["width"], modes=config["modes"], layers=config["layers"], padding=config["padding"])
    raise ValueError(config["model"])


def count_parameters(model: torch.nn.Module) -> int:
    """Real numbers in the model: a complex weight counts as two."""
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())


def make_optimiser(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW, in its faster fused form where PyTorch allows it (not for complex weights)."""
    fused = not any(p.is_complex() for p in model.parameters())
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=fused)


def predict(model, data: dict, config: dict, index=slice(None), full_precision: bool = False) -> torch.Tensor:
    """Images from the network. 16-bit by default, as in training; use full_precision for tiny differences between images.

    Turning autocast off is not enough: PyTorch also rounds the inputs of GPU
    convolutions to about 3 digits (TF32) unless told not to.
    """
    device = next(model.parameters()).device
    x = network_input(data["kappa"][index].to(device, non_blocking=True), data["source"][index].to(device, non_blocking=True),
                      config["source_input"], config["log_mean"], config["log_std"]).to(memory_format=torch.channels_last)
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = tf32 and not full_precision
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and not full_precision):
            out = model(x)
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
    return out.float()


@torch.no_grad()
def evaluate(model, data: dict, config: dict, batch: int = 64) -> torch.Tensor:
    model.eval()
    device = next(model.parameters()).device
    out = [relative_l2(predict(model, data, config, slice(i, i + batch)), data["image"][i : i + batch].to(device))
           for i in range(0, len(data["image"]), batch)]
    model.train()
    return torch.cat(out).cpu()


def fit(config: dict, train, val: dict, device: str, checkpoint: Path | None = None,
        stop_after: int | None = None, report_every: int = 10):
    """Train for config["epochs"] epochs and return (model, history, full config).

    train is a dict of tensors or a loader from lens_operator.loader.

    If the checkpoint exists, training continues from it and gives the same
    result as an uninterrupted run (up to GPU rounding). The last epoch is
    always used: there is no early stopping, so validation data picks nothing.
    """
    seed_everything(config["seed"])
    if isinstance(train, dict):
        train = MemoryPairs(train)
    # Up to 4,000 maps are plenty for one mean and one standard deviation.
    some = torch.randperm(len(train), generator=torch.Generator().manual_seed(0))[:4000].sort().values
    log = train.batch(some)["kappa"].log()
    config = {**config, "log_mean": log.mean().item(), "log_std": log.std().item()}
    # Channels-last only makes steps faster.
    model = build(config).to(device, memory_format=torch.channels_last)
    optimiser = make_optimiser(model, config["lr"], config["weight_decay"])
    count, batch = len(train), config["batch"]
    per_epoch = max(1, count // batch)
    total, warmup = config["epochs"] * per_epoch, max(1, config["epochs"] * per_epoch // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))
    history, first = [], 0
    if checkpoint and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["config"] != config:
            raise SystemExit(f"{checkpoint} was made with a different configuration")
        model.load_state_dict(state["model"]), optimiser.load_state_dict(state["optimiser"]), schedule.load_state_dict(state["schedule"])
        history, first = state["history"], state["epoch"]

    for epoch in range(first, min(config["epochs"], stop_after or config["epochs"])):
        start = time.perf_counter()
        # The order depends only on the seed and epoch, so resuming repeats it.
        order = torch.randperm(count, generator=torch.Generator().manual_seed(1000 * config["seed"] + epoch))
        running = 0.0
        for data in train.batches(order[: per_epoch * batch].split(batch) if count >= batch else [order]):
            loss = relative_l2(predict(model, data, config), data["image"].to(device, non_blocking=True)).mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            running += loss.detach()
        entry = {"epoch": epoch + 1, "train": float(running) / per_epoch, "seconds": time.perf_counter() - start}
        if (epoch + 1) % report_every == 0 or epoch + 1 == config["epochs"]:
            entry["val"] = evaluate(model, val, config).mean().item()
            print({k: round(v, 4) for k, v in entry.items()}, flush=True)
            if checkpoint:
                state = {"config": config, "model": model.state_dict(), "optimiser": optimiser.state_dict(),
                         "schedule": schedule.state_dict(), "history": history + [entry], "epoch": epoch + 1}
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save(state, checkpoint.with_suffix(".tmp"))
                checkpoint.with_suffix(".tmp").replace(checkpoint)
        history.append(entry)
    return model, history, config
