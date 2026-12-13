"""Signals derived from the raw readings.

Raw weather values are dominated by the daily cycle and by the season, so a
detector pointed at raw values mostly learns "cold nights are rare". Each
signal below removes that structure and exposes one kind of sensor fault.
Every signal only looks backwards in time, so it can be computed on a stream.
"""

import numpy as np
import pandas as pd

VOLATILITY_HOURS = 6
FLAT_RUN_CAP = 24
SEASONAL_LAGS = (24, 48, 72)
# Longest look-back any feature needs, in samples.
FEATURE_LOOKBACK = max(SEASONAL_LAGS)


def curvature(values: pd.Series) -> pd.Series:
    """
    Second difference: ``x[t] - 2*x[t-1] + x[t-2]``.

    A weather front moves the value and it stays moved, which is a large first
    difference but a small second one. A sensor spike goes up and comes straight
    back, which doubles in the second difference. This is the signal the rolling
    z-score watches.
    """
    return values.astype(float).diff().diff()


def flat_run(values: pd.Series, cap: int = FLAT_RUN_CAP) -> pd.Series:
    """How many samples in a row the value has been exactly unchanged (capped)."""
    changed = values.diff().ne(0)
    run = values.groupby(changed.cumsum()).cumcount()
    return run.clip(upper=cap).astype(float)


def build_features(data_frame: pd.DataFrame, channels: list[str]) -> pd.DataFrame:
    """
    Build the Isolation Forest's features. For each channel ``c``:

    * ``c_curvature``  second difference (spikes, noise)
    * ``c_volatility`` log of the std of the last few steps; jumps when a
                       sensor turns noisy
    * ``c_flat``       length of the current run of identical readings; a
                       healthy sensor rarely repeats itself for long
    * ``c_seasonal``   value minus the median of the same hour on the previous
                       three days (offsets, slow drift). The median keeps one
                       faulty day from echoing into the next day's baseline.
    """
    features = {}
    for channel in channels:
        values = data_frame[channel].astype(float)
        features[f"{channel}_curvature"] = curvature(values)
        features[f"{channel}_volatility"] = np.log(values.diff().rolling(VOLATILITY_HOURS).std() + 0.01)
        features[f"{channel}_flat"] = flat_run(values)
        same_hour = pd.concat([values.shift(lag) for lag in SEASONAL_LAGS], axis=1)
        features[f"{channel}_seasonal"] = values - same_hour.median(axis=1, skipna=False)
    return pd.DataFrame(features, index=data_frame.index)
