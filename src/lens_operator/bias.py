"""Bias of fitted lens parameters."""

import numpy as np


def bias(fitted: np.ndarray, true: np.ndarray, uncertainty: np.ndarray) -> tuple[float, float, float]:
    """How far fits are from the truth on average, for one parameter.

    fitted, true and uncertainty are (N,), one number per lens. uncertainty is
    the error bar the fit gave for that lens. Returns three numbers:
      1. the bias: the mean of fitted - true
      2. the standard error of that mean
      3. the bias divided by the median uncertainty
    """
    error = fitted - true  # signed, so that random errors cancel and a bias does not
    mean = error.mean()
    standard_error = error.std(ddof=1) / len(error) ** 0.5
    return float(mean), float(standard_error), float(mean / np.median(uncertainty))
