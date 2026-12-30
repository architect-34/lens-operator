import torch

from lens_operator.fno import FNO
from lens_operator.train import count_parameters, fit
from test_training import CONFIG, fake


def test_shape_other_sizes_and_every_weight_gets_a_gradient():
    torch.manual_seed(0)
    model = FNO(width=8, modes=4, layers=2, padding=4)
    assert model(torch.rand(1, 4, 24, 20)).shape == (1, 24, 20)
    out = model(torch.rand(2, 4, 16, 16))
    assert out.shape == (2, 16, 16)
    out.square().sum().backward()
    assert all(p.grad is not None and p.grad.abs().max() > 0 for p in model.parameters())


def test_every_output_pixel_depends_on_the_whole_input():
    torch.manual_seed(0)
    model = FNO(width=8, modes=4, layers=1, padding=4)
    x = torch.rand(1, 4, 16, 16, requires_grad=True)
    model(x)[0, 0, 0].backward()
    assert (x.grad.abs().sum(1) > 0).all()


def test_complex_weights_count_twice():
    model = torch.nn.Module()
    model.a = torch.nn.Parameter(torch.zeros(3, dtype=torch.cfloat))
    model.b = torch.nn.Parameter(torch.zeros(5))
    assert count_parameters(model) == 11


def test_training_moves_real_and_imaginary_parts_and_resumes(tmp_path):
    config = {**{k: v for k, v in CONFIG.items() if k != "levels"}, "model": "fno", "modes": 4, "layers": 2, "padding": 4}
    train, val = fake(12), fake(4)
    whole, _, _ = fit(config, train, val, "cpu", report_every=2)
    start, _, _ = fit({**config, "lr": 0.0}, train, val, "cpu", report_every=4)
    moved = whole.blocks[0].fourier.low - start.blocks[0].fourier.low
    assert moved.real.abs().max() > 1e-4 and moved.imag.abs().max() > 1e-4
    fit(config, train, val, "cpu", tmp_path / "c.pt", stop_after=2, report_every=2)
    resumed, _, _ = fit(config, train, val, "cpu", tmp_path / "c.pt", report_every=2)
    for a, b in zip(whole.parameters(), resumed.parameters()):
        torch.testing.assert_close(a, b)
