import numpy as np
import pandas as pd
import pytest

from src.detection.features import build_features, curvature, flat_run
from src.ingestion.faults import FAULT_KINDS, apply_fault, inject_faults

CHANNELS = ["temperature", "relative_humidity"]


def test_curvature_doubles_a_spike_but_not_a_step():
    spike = pd.Series([0.0, 0.0, 0.0, 5.0, 0.0, 0.0])
    step = pd.Series([0.0, 0.0, 0.0, 5.0, 5.0, 5.0])

    assert curvature(spike).abs().max() == 10.0
    assert curvature(step).abs().max() == 5.0


def test_flat_run_counts_repeats_and_caps():
    values = pd.Series([1.0, 2.0, 2.0, 2.0, 3.0] + [4.0] * 40)

    run = flat_run(values, cap=24)

    assert list(run.iloc[:5]) == [0, 0, 1, 2, 0]
    assert run.iloc[-1] == 24


def test_features_have_expected_columns_and_no_lookahead(weather):
    features = build_features(weather, CHANNELS)
    assert list(features.columns) == [
        f"{c}_{kind}" for c in CHANNELS for kind in ("curvature", "volatility", "flat", "seasonal")
    ]

    # Changing the future must not change features in the past.
    changed = weather.copy()
    changed.iloc[500:] += 50
    pd.testing.assert_frame_equal(build_features(changed, CHANNELS).iloc[:500], features.iloc[:500])


def test_seasonal_feature_survives_one_bad_day(weather):
    clean = build_features(weather, CHANNELS)["temperature_seasonal"]
    faulty = weather.copy()
    faulty.iloc[240, 0] += 30   # a spike ten days in

    seasonal = build_features(faulty, CHANNELS)["temperature_seasonal"]

    # The spike shows up where it happened, and does not echo 24 hours later.
    assert seasonal.iloc[240] - clean.iloc[240] == pytest.approx(30)
    assert seasonal.iloc[264] == pytest.approx(clean.iloc[264])


def test_inject_faults_is_reproducible_and_leaves_input_untouched(weather):
    original = weather.copy()

    faulty_a, events_a = inject_faults(weather, events_per_kind=1, seed=5)
    faulty_b, events_b = inject_faults(weather, events_per_kind=1, seed=5)

    pd.testing.assert_frame_equal(weather, original)
    pd.testing.assert_frame_equal(faulty_a, faulty_b)
    assert [e.to_dict() for e in events_a] == [e.to_dict() for e in events_b]
    assert sorted(e.kind for e in events_a) == sorted(FAULT_KINDS)


def test_faults_only_change_their_own_span_and_never_overlap(weather):
    faulty, events = inject_faults(weather, events_per_kind=1, seed=2)

    changed = (faulty != weather).any(axis=1).to_numpy()
    covered = np.zeros(len(weather), dtype=bool)
    for event in events:
        assert not covered[event.start:event.end].any()
        covered[event.start:event.end] = True
    assert not changed[~covered].any()


def test_each_fault_kind_has_its_shape(weather):
    rng = np.random.default_rng(0)
    frame = weather.astype(float).copy()

    apply_fault(frame, "spike", "temperature", 100, 1, rng, magnitude=8.0)
    apply_fault(frame, "stuck", "temperature", 200, 10, rng)
    apply_fault(frame, "drift", "temperature", 300, 24, rng, magnitude=6.0)

    assert frame["temperature"].iloc[100] == pytest.approx(weather["temperature"].iloc[100] + 8.0)
    assert frame["temperature"].iloc[200:210].nunique() == 1
    drift = frame["temperature"].iloc[300:324] - weather["temperature"].iloc[300:324]
    assert drift.iloc[0] == pytest.approx(0.0) and drift.iloc[-1] == pytest.approx(6.0)
    assert drift.is_monotonic_increasing


def test_humidity_faults_stay_in_physical_range(weather):
    faulty, _ = inject_faults(weather, events_per_kind=2, seed=9, kinds=("spike", "noise"))

    assert faulty["relative_humidity"].between(0, 100).all()


def test_too_many_faults_for_the_series_raises(weather):
    with pytest.raises(ValueError, match="too short"):
        inject_faults(weather.iloc[:200], events_per_kind=5)
