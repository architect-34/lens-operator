import pytest
import torch

from lens_operator.inputs import KAPPA_FOV, OPTIONS, SOURCE_FOV, network_input, source_on_image_grid
from lens_operator.train import fit, relative_l2
from lens_operator.unet import UNet

CONFIG = {"model": "unet", "width": 8, "levels": 2, "source_input": "native", "lr": 1e-3, "weight_decay": 1e-4,
          "batch": 4, "epochs": 4, "seed": 3}


def fake(count, n=16):
    g = torch.Generator().manual_seed(count)
    return {"kappa": 0.1 + torch.rand(count, n, n, generator=g), "source": torch.rand(count, n, n, generator=g),
            "image": 0.1 + torch.rand(count, n, n, generator=g)}


def test_relative_l2():
    target = torch.ones(2, 4, 4)
    assert relative_l2(torch.stack((target[0], 1.5 * target[1])), target).tolist() == pytest.approx([0, 0.5])


def test_unet_shape_and_every_weight_gets_a_gradient():
    model = UNet(width=8, levels=3)
    out = model(torch.rand(2, 4, 32, 32))
    assert out.shape == (2, 32, 32)
    out.square().sum().backward()
    assert all(p.grad is not None and p.grad.any() for p in model.parameters())


def test_resampled_source_keeps_total_light_and_position():
    # A smooth blob right of centre: hard edges would test the sampling density, not the geometry.
    i = torch.arange(128.0)
    source = torch.exp(-((i[:, None] - 64.5) ** 2 + (i[None] - 94.5) ** 2) / (2 * 4.0**2))[None]
    out = source_on_image_grid(source)[0]
    light = source.sum() * (SOURCE_FOV / 128) ** 2
    assert (out.sum() * (KAPPA_FOV / 128) ** 2 / light).item() == pytest.approx(1, abs=1e-3)
    x = (torch.arange(128) - 63.5) * KAPPA_FOV / 128
    assert ((out.sum(0) * x).sum() / out.sum()).item() == pytest.approx((94.5 - 63.5) * SOURCE_FOV / 128, abs=1e-3)


@pytest.mark.parametrize("option", OPTIONS)
def test_network_input_channels(option):
    data = fake(3)
    x = network_input(data["kappa"], data["source"], option, 0.0, 1.0)
    assert x.shape == (3, 4, 16, 16) and torch.isfinite(x).all()
    torch.testing.assert_close(x[:, 0], data["kappa"].log())


def test_resuming_matches_an_uninterrupted_run(tmp_path):
    train, val = fake(12), fake(4)
    whole, _, _ = fit(CONFIG, train, val, "cpu", report_every=2)
    fit(CONFIG, train, val, "cpu", tmp_path / "c.pt", stop_after=2, report_every=2)
    resumed, history, _ = fit(CONFIG, train, val, "cpu", tmp_path / "c.pt", report_every=2)
    assert [h["epoch"] for h in history] == [1, 2, 3, 4]
    for a, b in zip(whole.parameters(), resumed.parameters()):
        torch.testing.assert_close(a, b)
