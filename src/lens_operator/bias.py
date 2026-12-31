"""Bias of fitted lens parameters. To be written by Avi; this is only the outline."""

import numpy as np


def bias(fitted: np.ndarray, true: np.ndarray, uncertainty: np.ndarray) -> tuple[float, float, float]:
    """How far fits are from the truth on average, for one parameter.

    fitted, true and uncertainty are (N,), one number per lens. uncertainty is
    the error bar the fit gave for that lens. Returns three numbers:
      1. the bias: the mean of fitted - true
      2. the standard error of that mean
      3. the bias divided by the median uncertainty

    Outline:
      a. error of each lens, with its sign (no absolute values)
      b. their mean
      c. their sample standard deviation (divide by N - 1), then the standard
         error of the mean from it
      d. the mean from b over the median uncertainty
    """
    raise NotImplementedError("Avi's part")
