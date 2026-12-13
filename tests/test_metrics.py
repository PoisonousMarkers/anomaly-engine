import numpy as np
import pytest

from src.evaluation.metrics import evaluate_flags, group_alarms
from src.ingestion.faults import FaultEvent


def flags_at(length, *indices):
    flags = np.zeros(length, dtype=bool)
    flags[list(indices)] = True
    return flags


def test_group_alarms_merges_nearby_flags():
    assert group_alarms(flags_at(50, 3, 4, 6, 20, 40, 41)) == [(3, 7), (20, 21), (40, 42)]
    assert group_alarms(np.zeros(10, dtype=bool)) == []


def test_perfect_detection():
    events = [FaultEvent("stuck", "temperature", 10, 20, 0.0), FaultEvent("noise", "temperature", 60, 70, 1.0)]

    result = evaluate_flags(flags_at(100, 12, 65), events)

    assert result["recall"] == 1.0 and result["precision"] == 1.0 and result["f1"] == 1.0
    assert result["false_alarms"] == 0
    assert result["median_delay_hours"] == 3.5


def test_false_alarm_and_missed_event():
    events = [FaultEvent("stuck", "temperature", 10, 20, 0.0), FaultEvent("drift", "temperature", 60, 70, 1.0)]

    result = evaluate_flags(flags_at(168, 12, 120), events)

    assert result["recall"] == 0.5
    assert result["precision"] == 0.5
    assert result["false_alarms_per_week"] == pytest.approx(1.0)
    assert result["recall_by_kind"] == {"stuck": 1.0, "drift": 0.0}


def test_spike_may_be_confirmed_shortly_after_it_starts():
    events = [FaultEvent("spike", "temperature", 50, 51, 8.0)]

    assert evaluate_flags(flags_at(100, 51), events)["recall"] == 1.0
    assert evaluate_flags(flags_at(100, 55), events)["recall"] == 0.0


def test_flag_in_grace_period_is_neither_hit_nor_false_alarm():
    events = [FaultEvent("drift", "temperature", 10, 40, 5.0)]

    result = evaluate_flags(flags_at(100, 42), events)

    assert result["recall"] == 0.0
    assert result["false_alarms"] == 0


def test_no_flags_at_all():
    result = evaluate_flags(np.zeros(100, dtype=bool), [FaultEvent("spike", "temperature", 5, 6, 1.0)])

    assert result["recall"] == 0.0 and result["f1"] == 0.0
    assert result["median_delay_hours"] is None


def test_flagging_everything_is_not_rewarded():
    events = [FaultEvent("stuck", "temperature", 100, 120, 0.0)]

    result = evaluate_flags(np.ones(24 * 28, dtype=bool), events)

    # One continuous alarm is cut into day-long pieces, and most of them hit nothing.
    assert result["recall"] == 1.0
    assert result["precision"] < 0.1
    assert result["false_alarms_per_week"] > 5
    assert result["flagged_clean_hours_per_week"] > 150


def test_grace_only_alarm_is_left_out_of_precision():
    events = [FaultEvent("drift", "temperature", 10, 40, 5.0)]

    grace_only = evaluate_flags(flags_at(200, 42), events)
    with_false_alarm = evaluate_flags(flags_at(200, 42, 150), events)

    assert np.isnan(grace_only["precision"])
    assert with_false_alarm["precision"] == 0.0 and with_false_alarm["false_alarms"] == 1
