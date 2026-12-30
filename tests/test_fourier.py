import math

import torch

from lens_operator.fourier import FourierLayer


def wave(n, kx, ky, shift=0.0):
    """cos(2 pi (kx x + ky y) / n + shift) as a (1, 1, n, n) image."""
    i = torch.arange(n) * 2 * math.pi / n
    return torch.cos(kx * i[None, :] + ky * i[:, None] + shift)[None, None]


def filled(low, high, modes=4):
    layer = FourierLayer(1, 1, modes)
    with torch.no_grad():
        layer.low.fill_(low)
        layer.high.fill_(high)
    return layer


def test_tiny_example_weight_one_passes_low_waves_and_blocks_high_ones():
    layer = filled(1, 1)
    for kx, ky in ((0, 0), (1, 0), (3, 2), (2, -3)):
        torch.testing.assert_close(layer(wave(16, kx, ky, 0.3)), wave(16, kx, ky, 0.3), atol=1e-5, rtol=0)
    for kx, ky in ((5, 0), (1, 6), (2, -6)):
        assert layer(wave(16, kx, ky, 0.3)).abs().max() < 1e-5


def test_weight_phase_shifts_the_wave():
    """Multiplying by i moves a wave a quarter of its period."""
    out = filled(1j, 1j)(wave(16, 2, 1))
    torch.testing.assert_close(out, wave(16, 2, 1, math.pi / 2), atol=1e-5, rtol=0)


def test_low_and_high_act_on_positive_and_negative_y_frequencies():
    layer = filled(1, 0)
    torch.testing.assert_close(layer(wave(16, 2, 3)), wave(16, 2, 3), atol=1e-5, rtol=0)
    assert layer(wave(16, 2, -3)).abs().max() < 1e-5


def test_channels_are_mixed():
    layer = FourierLayer(2, 1, 4)
    with torch.no_grad():
        for weight in (layer.low, layer.high):
            weight[0], weight[1] = 2, -1
    a, b = wave(16, 1, 1), wave(16, 2, -1)
    torch.testing.assert_close(layer(torch.cat((a, b), 1)), 2 * a - b, atol=1e-5, rtol=0)


def test_shapes_including_odd_sizes():
    layer = FourierLayer(3, 5, 4)
    for h, w in ((16, 16), (17, 21), (24, 16)):
        out = layer(torch.rand(2, 3, h, w))
        assert out.shape == (2, 5, h, w) and out.dtype == torch.float32


def test_same_function_at_two_resolutions():
    torch.manual_seed(0)
    layer = FourierLayer(1, 1, 4)
    coarse = layer(wave(16, 2, 1, 0.4) + wave(16, 1, -3))
    fine = layer(wave(32, 2, 1, 0.4) + wave(32, 1, -3))
    torch.testing.assert_close(fine[..., ::2, ::2], coarse, atol=1e-5, rtol=0)


def test_works_in_16_bit_training_and_all_weights_learn():
    torch.manual_seed(0)
    layer = FourierLayer(2, 3, 4)
    layer(torch.rand(2, 2, 16, 16).bfloat16()).square().sum().backward()
    for weight in (layer.low, layer.high):
        assert weight.is_complex() and weight.shape == (2, 3, 4, 4)
        assert torch.isfinite(weight.grad.abs()).all() and weight.grad.abs().amin() > 0
