"""Rolling z-score: how unusual is each value compared with the window before it."""

import numpy as np
import pandas as pd

MAD_TO_STD = 1.4826  # scales the median absolute deviation to a normal std
_EPS = 1e-9


def _mad(values: np.ndarray) -> float:
    values = values[~np.isnan(values)]
    if values.size == 0:
        return np.nan
    return float(np.median(np.abs(values - np.median(values))))


def rolling_zscore(series: pd.Series, window: int = 100, robust: bool = True) -> pd.Series:
    """
    Score each point against the ``window`` points before it.

    The window is strictly trailing (the point being scored is not part of its
    own baseline), so one outlier cannot hide itself and the result is the same
    whether the series is scored in one batch or one reading at a time.

    Args:
        series: The values to score.
        window: Number of previous points that form the baseline.
        robust: Use median and MAD instead of mean and standard deviation, so
            earlier outliers in the window do not inflate the baseline.
    Returns:
        A series of z-scores. It is NaN until a full window is available.
    """
    if window < 2:
        raise ValueError("window must be at least 2")

    previous = series.shift(1)
    rolling = previous.rolling(window, min_periods=window)
    std = rolling.std()

    if robust:
        center = rolling.median()
        scale = MAD_TO_STD * rolling.apply(_mad, raw=True)
        # Quantised sensors can give MAD == 0; fall back to the plain std there.
        scale = scale.where(scale > _EPS, std)
    else:
        center = rolling.mean()
        scale = std

    z = (series - center) / scale.where(scale > _EPS)
    # A perfectly flat baseline has no scale: only an actual change is unusual.
    flat = scale.notna() & ~(scale > _EPS)
    z = z.where(~flat, np.where(series == center, 0.0, np.inf * np.sign(series - center)))
    return z
