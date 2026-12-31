"""Tests for the bias calculation. They are skipped until it is written."""

import numpy as np
import pytest

from lens_operator.bias import bias


def run(*arrays):
    try:
        return bias(*(np.asarray(a, dtype=float) for a in arrays))
    except NotImplementedError:
        pytest.skip("bias() is not written yet")


TRUE = [1.50, 1.20, 1.80, 1.40]


def test_worked_example():
    """Errors +0.02, +0.01, +0.03, +0.02."""
    value, error, ratio = run([1.52, 1.21, 1.83, 1.42], TRUE, [0.03, 0.04, 0.04, 0.05])
    assert value == pytest.approx(0.02)
    assert error == pytest.approx(0.0040825, rel=1e-4)
    assert ratio == pytest.approx(0.5)


def test_sign_is_kept():
    assert run([1.48, 1.19, 1.77, 1.38], TRUE, [0.04] * 4)[0] == pytest.approx(-0.02)


def test_opposite_errors_cancel_but_leave_uncertainty():
    value, error, ratio = run([1.6, 1.1, 1.9, 1.3], TRUE, [0.1] * 4)
    assert value == pytest.approx(0, abs=1e-12) and ratio == pytest.approx(0, abs=1e-12)
    assert error == pytest.approx(0.057735, rel=1e-4)


def test_standard_error_shrinks_with_more_lenses():
    noise = np.random.default_rng(0).normal(size=40000)
    few, many = (run(noise[:n], np.zeros(n), np.ones(n))[1] for n in (400, 40000))
    assert few / many == pytest.approx(10, rel=0.1)


def test_finds_a_known_bias_in_noise():
    noise = np.random.default_rng(1).normal(scale=0.05, size=5000)
    value, error, ratio = run(1.5 + 0.01 + noise, np.full(5000, 1.5), np.full(5000, 0.05))
    assert abs(value - 0.01) < 3 * error
    assert ratio == pytest.approx(0.2, abs=0.05)
