"""Event-level scoring of anomaly flags against injected fault events.

Point-by-point accuracy is a poor fit for faults that last hours: the first
hour of a slow drift is indistinguishable from weather, and nobody needs fifty
alerts for one stuck sensor. So scoring works on events and alarms instead:

* recall    - share of fault events with at least one flag while the fault is active
              (or within CONFIRM_HOURS of its start: a one-sample spike can only be
              told from a weather front once the value has come back down)
* precision - share of alarms (runs of nearby flags) that overlap an active fault
* false alarms per week - alarms that overlap no fault

Alarms that fall only in the short grace period after a fault ends (rolling
features are still settling) are left out: they count neither for nor against.
An alarm is cut every MAX_ALARM_HOURS, so a detector cannot hide false alarms
by flagging continuously, and ``flagged_clean_hours_per_week`` reports the raw
amount of flagging outside faults as a second check.
"""

import numpy as np

GRACE_HOURS = 6
MERGE_GAP_HOURS = 3
CONFIRM_HOURS = 3
MAX_ALARM_HOURS = 24


def group_alarms(flags: np.ndarray, merge_gap: int = MERGE_GAP_HOURS,
                 max_length: int = MAX_ALARM_HOURS) -> list[tuple[int, int]]:
    """
    Merge flagged samples that are at most ``merge_gap`` apart into (start, end)
    alarms, then cut any alarm longer than ``max_length`` into pieces.
    """
    indices = np.flatnonzero(flags)
    if indices.size == 0:
        return []
    merged = []
    start = previous = int(indices[0])
    for index in indices[1:]:
        index = int(index)
        if index - previous > merge_gap:
            merged.append((start, previous + 1))
            start = index
        previous = index
    merged.append((start, previous + 1))

    alarms = []
    for start, end in merged:
        for piece in range(start, end, max_length):
            alarms.append((piece, min(piece + max_length, end)))
    return alarms


def evaluate_flags(flags, events, grace: int = GRACE_HOURS, merge_gap: int = MERGE_GAP_HOURS) -> dict:
    """Score boolean ``flags`` (one per sample) against a list of FaultEvent."""
    flags = np.asarray(flags, dtype=bool)
    active = np.zeros(len(flags), dtype=bool)
    settling = np.zeros(len(flags), dtype=bool)
    for event in events:
        active[event.start:max(event.end, event.start + CONFIRM_HOURS)] = True
        settling[event.end:event.end + grace] = True

    detected, delays = [], []
    by_kind: dict[str, list[bool]] = {}
    for event in events:
        hits = np.flatnonzero(flags[event.start:max(event.end, event.start + CONFIRM_HOURS)])
        found = hits.size > 0
        detected.append(found)
        by_kind.setdefault(event.kind, []).append(found)
        if found:
            delays.append(int(hits[0]))

    true_alarms = false_alarms = 0
    for start, end in group_alarms(flags, merge_gap):
        if active[start:end].any():
            true_alarms += 1
        elif not settling[start:end].any():
            false_alarms += 1

    weeks = len(flags) / 168.0
    recall = float(np.mean(detected)) if detected else 0.0
    counted = true_alarms + false_alarms
    precision = true_alarms / counted if counted else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if counted and precision + recall else 0.0
    return {
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "false_alarms": false_alarms,
        "false_alarms_per_week": false_alarms / weeks,
        "flagged_clean_hours_per_week": float((flags & ~active & ~settling).sum() / weeks),
        "median_delay_hours": float(np.median(delays)) if delays else None,
        "recall_by_kind": {kind: float(np.mean(found)) for kind, found in by_kind.items()},
    }
