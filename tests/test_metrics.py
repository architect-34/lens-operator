import json
from pathlib import Path

import numpy as np
import pytest
import torch

from lens_operator.metrics import arc_mask, halo_interval, image_metrics, masked_error, ring_power, thick_mask

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "evaluation.json").read_text())
FOV, N = 7.688719272613525, 128


def test_arc_mask_scales_with_the_image():
    image = torch.rand(2, 16, 16)
    assert torch.equal(arc_mask(image, 0.1), arc_mask(5 * image, 0.1))
    assert arc_mask(torch.tensor([[[1.0, 0.11], [0.09, 0.0]]]), 0.1).tolist() == [[[True, True], [False, False]]]


def test_thick_mask_keeps_blocks_and_drops_lines():
    mask = torch.zeros(1, 40, 40, dtype=torch.bool)
    mask[0, 5:12, 5:12] = True      # exactly 7 x 7: thick
    mask[0, 20:26, 2:38] = True     # 6 wide: thin
    mask[0, 33:40, 33:40] = True    # 7 x 7 in the corner: thick
    expected = mask.clone()
    expected[0, 20:26] = False
    assert torch.equal(thick_mask(mask, 7), expected)


def test_masked_error_ignores_other_pixels():
    truth, wrong = torch.ones(1, 4, 4), torch.ones(1, 4, 4)
    wrong[0, 0, 0], wrong[0, 3, 3] = 3.0, 100.0
    mask = torch.zeros(1, 4, 4)
    mask[0, 0] = 1
    assert masked_error(wrong, truth, mask).item() == pytest.approx(1.0)


def test_ring_power_finds_a_wave_and_conserves_power():
    x = torch.arange(N, dtype=torch.float64) * FOV / N
    wave = torch.sin(2 * torch.pi * 20 / FOV * x).expand(1, N, N)  # 2.60 cycles per arcsec
    power = ring_power(wave, FOV, 1.0, 8.0)[0]
    assert power.argmax() == 2 and power[2] / power.sum() == pytest.approx(1)
    image = torch.rand(1, N, N, dtype=torch.float64)
    assert ring_power(image, FOV, 1.0, 12.0).sum().item() == pytest.approx(N**2 * image.square().sum().item())


def test_scaled_prediction_gives_known_metrics():
    truth = torch.zeros(1, N, N)
    truth[0, 30:60, 30:60], truth[0, 80:83, 20:100] = 1.0, 0.5
    m = image_metrics(1.1 * truth, truth, FOV, CONFIG)
    for key in ("l2", "arc", "thin", "thick", "flux", "arc_0.05", "arc_0.2"):
        assert m[key].item() == pytest.approx(0.1, rel=1e-4), key
    assert m["arc_share"].item() == pytest.approx(1)
    assert m["frequency"].numpy() == pytest.approx(0.1, rel=1e-4)
    assert m["power_ratio"].numpy() == pytest.approx(1.21, rel=1e-4)


def test_thin_error_is_missing_without_thin_pixels():
    truth = torch.zeros(1, N, N)
    truth[0, 30:60, 30:60] = 1
    assert torch.isnan(image_metrics(0.9 * truth, truth, FOV, CONFIG)["thin"]).all()


@pytest.mark.parametrize("statistic", ["mean", "median"])
def test_interval_is_wider_when_images_share_halos(statistic):
    rng = np.random.default_rng(0)
    values = np.repeat(rng.normal(size=100), 20) + 0.1 * rng.normal(size=2000)
    low, high = halo_interval(values, np.repeat(np.arange(100), 20), 500, statistic)
    a, b = halo_interval(values, np.arange(2000), 500, statistic)
    assert high - low > 2.5 * (b - a)
    assert low < getattr(np, statistic)(values) < high
