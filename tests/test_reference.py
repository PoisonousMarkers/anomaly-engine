import numpy as np
import pandas as pd

from src.ingestion.faults import inject_faults
from src.ingestion.weather import CHANNELS, join_reference, reference_column
from tests.conftest import make_weather


def test_join_adds_one_reference_column_per_channel():
    primary, reference = make_weather(days=5, seed=0), make_weather(days=5, seed=1)

    joined = join_reference(primary, reference)

    assert list(joined.columns) == CHANNELS + [reference_column(c) for c in CHANNELS]
    pd.testing.assert_frame_equal(joined[CHANNELS], primary)
    assert (joined["temperature_ref"] == reference["temperature"]).all()


def test_join_keeps_primary_rows_when_the_reference_has_gaps():
    primary, reference = make_weather(days=5, seed=0), make_weather(days=5, seed=1)

    joined = join_reference(primary, reference.drop(reference.index[10:20]))

    assert len(joined) == len(primary)
    assert joined["temperature_ref"].iloc[10:20].isna().all()
    assert joined["temperature"].notna().all()


def test_fault_injection_never_touches_the_reference():
    joined = join_reference(make_weather(days=30, seed=0), make_weather(days=30, seed=1))

    faulty, events = inject_faults(joined, events_per_kind=1, seed=4)

    reference_columns = [reference_column(c) for c in CHANNELS]
    pd.testing.assert_frame_equal(faulty[reference_columns], joined[reference_columns])
    assert {event.channel for event in events} <= set(CHANNELS)
    assert not np.allclose(faulty[CHANNELS].to_numpy(), joined[CHANNELS].to_numpy())


def test_replay_pipeline_streams_the_reference_next_to_the_primary(config, monkeypatch):
    import asyncio

    import src.pipeline as pipeline_module
    from src.pipeline import Pipeline

    calls = []

    def fake_history(latitude, longitude, start_date, end_date, cache_path=None):
        calls.append((latitude, longitude, cache_path.name))
        return make_weather(days=40, seed=int(latitude))

    monkeypatch.setattr(pipeline_module, "fetch_weather_history", fake_history)
    config["data_source"]["reference"] = {"name": "neighbour", "latitude": 3.0, "longitude": 4.0}
    config["data_source"]["replay"] = {"start_date": "2025-01-01", "end_date": "2025-02-09", "warmup_days": 30,
                                       "readings_per_second": 0, "inject_faults": False}

    pipeline = Pipeline(config)
    pipeline.prepare()

    async def first_reading():
        async for timestamp, values in pipeline._source:
            return values

    values = asyncio.run(first_reading())

    # Both stations are fetched, each into its own cache file, and travel together.
    assert [(lat, lon) for lat, lon, _ in calls] == [(1.0, 2.0), (3.0, 4.0)]
    assert len({name for _, _, name in calls}) == 2
    assert set(values) == {"temperature", "relative_humidity", "temperature_ref", "relative_humidity_ref"}


# ---------------------------------------------------------------- the detector

from src.detection.engine import AnomalyEngine
from src.detection.reference import reference_deviation


def joined_weather(days=60):
    return join_reference(make_weather(days=days, seed=0), make_weather(days=days, seed=1))


def reference_engine(history, **kwargs):
    return AnomalyEngine(CHANNELS, z_score_threshold=12.0, window_size=100, contamination=0.002,
                         n_estimators=50, reference_threshold=6.0, **kwargs).fit(history)


def add_drift(frame, start, hours, size):
    frame = frame.copy()
    frame.iloc[start:start + hours, 0] += np.linspace(0, size, hours)
    return frame


def test_deviation_ignores_weather_both_stations_share():
    data = joined_weather()
    front = np.zeros(len(data)); front[800:] = 9.0           # a front moves both stations
    shared = reference_deviation(data["temperature"] + front, data["temperature_ref"] + front)
    alone = reference_deviation(data["temperature"] + front, data["temperature_ref"])

    assert shared.iloc[800:900].abs().max() < 1.0
    # A permanent offset is news for about half a week, until it becomes the usual offset.
    assert alone.iloc[812:880].abs().min() > 7.0


def test_deviation_is_strictly_backward_looking():
    data = joined_weather()
    changed = data.copy()
    changed.iloc[900:, 0] += 30

    pd.testing.assert_series_equal(
        reference_deviation(changed["temperature"], changed["temperature_ref"]).iloc[:900],
        reference_deviation(data["temperature"], data["temperature_ref"]).iloc[:900])


def test_slow_drift_is_caught_only_by_the_reference_detector():
    data = joined_weather()
    history, live = data.iloc[:960], add_drift(data.iloc[960:], start=100, hours=36, size=8.0)
    engine = reference_engine(history)

    detections = [engine.process(t, row.to_dict()) for t, row in live.iterrows()]

    during = [d for d in detections[100:136] if d.is_anomaly]
    assert during, "the drift should be flagged while it is happening"
    assert all(d.detectors == ["reference"] for d in during)
    assert during[0].channels == ["temperature"]
    assert "away from the reference station" in during[0].reasons[0]
    assert not any(d.is_anomaly for d in detections[:100])


def test_streaming_matches_batch_with_a_reference():
    data = joined_weather()
    history, live = data.iloc[:960], add_drift(data.iloc[960:], start=100, hours=36, size=8.0)
    engine = reference_engine(history)

    batch = engine.score_frame(pd.concat([history, live])).loc[live.index]
    detections = [engine.process(t, row.to_dict()) for t, row in live.iterrows()]

    assert [d.is_anomaly for d in detections] == list(batch["anomaly"])
    assert np.allclose([d.reference_scores["temperature"] for d in detections], batch["ref_temperature"])


def test_gap_in_the_reference_is_not_an_anomaly():
    data = joined_weather()
    engine = reference_engine(data.iloc[:960])
    row = data.iloc[960].to_dict()
    row["temperature_ref"] = None

    detection = engine.process(data.index[960], row)

    assert not detection.is_anomaly
    assert detection.to_dict()["reference_values"]["temperature"] is None


def test_reference_detector_is_off_without_reference_data_or_threshold():
    data = joined_weather()

    without_columns = reference_engine(data[CHANNELS].iloc[:960])
    without_threshold = AnomalyEngine(CHANNELS, n_estimators=50).fit(data.iloc[:960])

    assert not without_columns.has_reference and not without_threshold.has_reference
    assert "reference_flag" not in without_columns.score_frame(data[CHANNELS].iloc[960:])
