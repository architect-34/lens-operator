import pytest
import torch

from lens_operator.train import predict


class Probe(torch.nn.Module):
    """Records the precision settings in force while it runs."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, x):
        self.seen = (torch.backends.cudnn.allow_tf32, torch.is_autocast_enabled(x.device.type))
        return x[:, 0]


@pytest.mark.parametrize("full", [True, False])
def test_full_precision_turns_off_both_kinds_of_rounding(full):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, before = Probe().to(device), torch.backends.cudnn.allow_tf32
    data = {"kappa": torch.ones(1, 128, 128), "source": torch.ones(1, 128, 128)}
    predict(model, data, {"source_input": "native", "log_mean": 0.0, "log_std": 1.0}, full_precision=full)
    assert model.seen == ((False, False) if full else (before, device == "cuda"))
    assert torch.backends.cudnn.allow_tf32 == before
