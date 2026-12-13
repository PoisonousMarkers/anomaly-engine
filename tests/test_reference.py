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
