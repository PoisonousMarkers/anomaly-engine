"""Reference comparison: is this sensor moving away from a neighbour?

Slow drift is invisible to a single sensor, because a ramp of a few tenths of
a degree per hour is exactly what a warm front looks like. Two nearby stations
see the same front, though, so the difference between them stays put while the
weather moves. A sensor that drifts walks away from that difference.
"""

import pandas as pd

BASELINE_HOURS = 168   # the usual offset between the two stations is taken over the last week
SMOOTHING_HOURS = 12   # drift is slow, so average out hour-to-hour disagreement
# Rows of history the newest reading needs for this signal.
REFERENCE_LOOKBACK = BASELINE_HOURS + SMOOTHING_HOURS + 1


def reference_deviation(values: pd.Series, reference: pd.Series) -> pd.Series:
    """
    How far the sensor has moved from the reference, relative to their usual
    offset, averaged over the last ``SMOOTHING_HOURS``.

    The usual offset is the median difference over the previous week. It is
    strictly trailing and a median, so a drift lasting a day or two barely
    shifts its own baseline. Gaps in the reference give NaN, never a flag.
    """
    difference = values.astype(float) - reference.astype(float)
    usual = difference.shift(1).rolling(BASELINE_HOURS, min_periods=BASELINE_HOURS // 2).median()
    return (difference - usual).rolling(SMOOTHING_HOURS, min_periods=SMOOTHING_HOURS).mean()
