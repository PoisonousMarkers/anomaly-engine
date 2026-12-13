"""Sensor fault injection.

Real weather archives carry no labels, so the benchmark and the replay demo
inject the classic sensor failure modes into real data and keep the ground
truth. Magnitudes are physical units per channel so results are interpretable.
"""

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

FAULT_KINDS = ("spike", "stuck", "noise", "drift")

# Per-channel fault sizes: (spike offset range, noise std, drift end-offset range, valid range)
CHANNEL_PROFILES = {
    "temperature": {"spike": (5.0, 12.0), "noise": 2.5, "drift": (5.0, 10.0), "limits": (-60.0, 60.0)},
    "relative_humidity": {"spike": (20.0, 40.0), "noise": 10.0, "drift": (20.0, 35.0), "limits": (0.0, 100.0)},
}

DURATION_HOURS = {"spike": (1, 1), "stuck": (8, 24), "noise": (6, 18), "drift": (24, 48)}


@dataclass
class FaultEvent:
    kind: str
    channel: str
    start: int      # first affected row (positional)
    end: int        # one past the last affected row
    magnitude: float

    def to_dict(self) -> dict:
        return asdict(self)


def _signed_offset(rng, low, high, value, limits):
    """Pick an offset in +/-[low, high] whose sign keeps the value inside the sensor range."""
    size = rng.uniform(low, high)
    sign = rng.choice([-1.0, 1.0])
    if not (limits[0] <= value + sign * size <= limits[1]):
        sign = -sign
    return sign * size


def apply_fault(data_frame: pd.DataFrame, kind: str, channel: str, start: int, length: int,
                rng: np.random.Generator, magnitude: float | None = None) -> FaultEvent:
    """Apply one fault in place and return its ground-truth record."""
    profile = CHANNEL_PROFILES[channel]
    limits = profile["limits"]
    column = data_frame.columns.get_loc(channel)
    end = min(start + length, len(data_frame))
    clean = data_frame.iloc[start:end, column].to_numpy(dtype=float)

    if kind == "spike":
        if magnitude is None:
            magnitude = _signed_offset(rng, *profile["spike"], clean[0], limits)
        faulty = clean + magnitude
    elif kind == "stuck":
        magnitude = 0.0
        # Freeze at the last good reading, so the fault is real from its first sample.
        held = float(data_frame.iloc[start - 1, column]) if start > 0 else clean[0]
        faulty = np.full_like(clean, held)
    elif kind == "noise":
        magnitude = profile["noise"] if magnitude is None else magnitude
        faulty = clean + rng.normal(0.0, magnitude, size=clean.size)
    elif kind == "drift":
        if magnitude is None:
            magnitude = _signed_offset(rng, *profile["drift"], clean.mean(), limits)
        faulty = clean + np.linspace(0.0, magnitude, clean.size)
    else:
        raise ValueError(f"Unknown fault kind: {kind}")

    data_frame.iloc[start:end, column] = np.clip(faulty, *limits)
    return FaultEvent(kind=kind, channel=channel, start=start, end=end, magnitude=float(magnitude))


def inject_faults(data_frame: pd.DataFrame, events_per_kind: int = 10, seed: int = 0,
                  kinds: tuple[str, ...] = FAULT_KINDS, min_gap_hours: int = 48,
                  margin: int = 0) -> tuple[pd.DataFrame, list[FaultEvent]]:
    """
    Return a copy of ``data_frame`` with faults injected, plus the ground truth.
    Args:
        events_per_kind: How many events of each kind to inject.
        seed: Seed for placement and magnitudes.
        min_gap_hours: Clean samples guaranteed between any two events.
        margin: Leading rows left untouched (detector warm-up).
    """
    rng = np.random.default_rng(seed)
    faulty = data_frame.copy()
    for channel in CHANNEL_PROFILES:
        if channel in faulty.columns:
            faulty[channel] = faulty[channel].astype(float)

    channels = [c for c in CHANNEL_PROFILES if c in faulty.columns]
    plan = [kind for kind in kinds for _ in range(events_per_kind)]
    rng.shuffle(plan)

    # Cut the series into equal slots, one event per slot, so events never overlap.
    longest = max(DURATION_HOURS[kind][1] for kind in kinds)
    slot = (len(faulty) - margin) // max(len(plan), 1)
    if slot < longest + min_gap_hours:
        raise ValueError("Series is too short for this many fault events")

    events = []
    for i, kind in enumerate(plan):
        low, high = DURATION_HOURS[kind]
        length = int(rng.integers(low, high + 1))
        slack = slot - min_gap_hours - length
        start = margin + i * slot + int(rng.integers(0, slack + 1))
        channel = str(rng.choice(channels))
        events.append(apply_fault(faulty, kind, channel, start, length, rng))
    return faulty, events
