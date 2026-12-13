import numpy as np
import pandas as pd
import pytest

from src.detection.engine import AnomalyEngine
from tests.conftest import make_weather

CHANNELS = ["temperature", "relative_humidity"]


def make_engine(history):
    return AnomalyEngine(CHANNELS, z_score_threshold=12.0, window_size=100,
                         contamination=0.002, n_estimators=50).fit(history)


def stream(engine, frame):
    return [engine.process(timestamp, row.to_dict()) for timestamp, row in frame.iterrows()]


def test_scoring_before_fit_raises(weather):
    with pytest.raises(RuntimeError, match="fit"):
        AnomalyEngine(CHANNELS).score_frame(weather)


def test_fit_needs_enough_history(weather):
    with pytest.raises(ValueError, match="history"):
        AnomalyEngine(CHANNELS).fit(weather.iloc[:50])


def test_clean_data_raises_almost_no_flags():
    data = make_weather(days=60)
    engine = make_engine(data.iloc[:720])

    scored = engine.score_frame(data.iloc[720:])

    assert scored["anomaly"].mean() < 0.01


def test_streaming_matches_batch():
    data = make_weather(days=40)
    history, live = data.iloc[:720], data.iloc[720:].copy()
    live.iloc[60, 0] += 9.0                              # a spike
    live.iloc[120:140, 1] = live.iloc[120, 1]            # a stuck humidity sensor

    engine = make_engine(history)
    batch = engine.score_frame(pd.concat([history, live])).loc[live.index]
    detections = stream(engine, live)

    assert [d.is_anomaly for d in detections] == list(batch["anomaly"])
    assert any(d.is_anomaly for d in detections)
    finite = np.isfinite(batch["z_temperature"])
    assert np.allclose([d.z_scores["temperature"] for d in detections], batch["z_temperature"], equal_nan=True) or \
        np.allclose(np.array([d.z_scores["temperature"] for d in detections])[finite], batch["z_temperature"][finite])
    assert np.allclose([d.forest_score for d in detections], batch["forest_score"])


def test_spike_is_caught_by_the_z_score_with_a_reason():
    data = make_weather(days=40)
    history, live = data.iloc[:720], data.iloc[720:].copy()
    live.iloc[60, 0] += 9.0
    engine = make_engine(history)

    detections = stream(engine, live)

    around_spike = [d for d in detections[60:63] if "z_score" in d.detectors]
    assert around_spike
    assert "temperature" in around_spike[0].channels
    assert "temperature changed abruptly" in around_spike[0].reasons[0]


def test_stuck_sensor_is_caught_by_the_forest_not_the_z_score():
    data = make_weather(days=40)
    history, live = data.iloc[:720], data.iloc[720:].copy()
    live.iloc[100:124, 1] = live.iloc[100, 1]
    engine = make_engine(history)

    detections = stream(engine, live)[100:124]

    flagged = [d for d in detections if d.is_anomaly]
    assert flagged
    assert all(d.detectors == ["isolation_forest"] for d in flagged)
    assert "relative_humidity" in flagged[0].channels
    assert "stuck sensor" in flagged[0].reasons[0]


def test_missing_reading_is_flagged_and_does_not_break_the_stream():
    data = make_weather(days=32)
    engine = make_engine(data.iloc[:720])
    live = data.iloc[720:]

    first = engine.process(live.index[0], {"temperature": None, "relative_humidity": 55.0})
    second = engine.process(live.index[1], live.iloc[1].to_dict())

    assert first.is_anomaly and "missing" in first.detectors
    assert first.channels == ["temperature"]
    assert first.values["temperature"] is None
    assert second.forest_score is not None and np.isfinite(second.forest_score)


def test_detection_serialises_to_plain_json():
    import json

    data = make_weather(days=32)
    engine = make_engine(data.iloc[:720])

    payload = engine.process(data.index[720], data.iloc[720].to_dict()).to_dict()

    assert json.loads(json.dumps(payload)) == payload
    assert set(payload) >= {"timestamp", "values", "z_scores", "forest_score", "is_anomaly", "detectors", "reasons"}


def test_lower_contamination_means_a_stricter_forest(weather):
    engine = make_engine(weather)

    assert engine.threshold_for(0.001) > engine.threshold_for(0.05)


def test_late_or_repeated_timestamp_is_rejected():
    data = make_weather(days=32)
    engine = make_engine(data.iloc[:720])
    engine.process(data.index[720], data.iloc[720].to_dict())

    with pytest.raises(ValueError, match="not newer"):
        engine.process(data.index[720], data.iloc[720].to_dict())
    with pytest.raises(ValueError, match="not newer"):
        engine.process(data.index[700], data.iloc[700].to_dict())
