import numpy as np
import pandas as pd
import pytest

from src.detection.zscore import rolling_zscore


def noise(rows=300, seed=1):
    return pd.Series(np.random.default_rng(seed).normal(0, 1, rows))


def test_nan_until_window_is_full():
    z = rolling_zscore(noise(), window=50)

    assert z.iloc[:50].isna().all()
    assert z.iloc[50:].notna().all()


def test_spike_gets_large_score_and_normal_points_do_not():
    series = noise()
    series.iloc[200] += 25

    z = rolling_zscore(series, window=100)

    assert z.iloc[200] > 15
    assert z.drop(index=200).abs().max() < 6


def test_point_is_not_part_of_its_own_baseline():
    series = pd.Series([1.0, 2.0] * 50 + [1000.0])

    z = rolling_zscore(series, window=20, robust=False)

    # If the spike were inside its own window it would inflate the std and cap z near sqrt(window).
    assert z.iloc[-1] > 1000


def test_robust_baseline_ignores_earlier_outliers():
    series = noise()
    series.iloc[150:155] += 100   # an earlier fault still inside the window
    series.iloc[200] += 12

    robust = rolling_zscore(series, window=100, robust=True)
    plain = rolling_zscore(series, window=100, robust=False)

    assert robust.iloc[200] > 8
    assert plain.iloc[200] < 1


def test_flat_baseline_does_not_divide_by_zero():
    series = pd.Series([5.0] * 30 + [5.0, 6.0])

    z = rolling_zscore(series, window=20)

    assert z.iloc[-2] == 0
    assert z.iloc[-1] == np.inf


def test_batch_matches_streaming_tail():
    series = noise(400)
    full = rolling_zscore(series, window=100)

    tail = rolling_zscore(series.iloc[-101:], window=100)

    assert tail.iloc[-1] == pytest.approx(full.iloc[-1])


def test_window_must_be_at_least_two():
    with pytest.raises(ValueError, match="window"):
        rolling_zscore(noise(), window=1)
