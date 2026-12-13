import asyncio

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.dashboard.app import create_app
from src.ingestion.stream import live_source, replay_source
from src.ingestion.weather import WeatherDataError
from src.pipeline import Pipeline
from tests.conftest import make_weather


@pytest.fixture
def pipeline(config):
    """A pipeline trained on synthetic history, with no network involved."""
    pipeline = Pipeline(config)
    pipeline.engine.fit(make_weather(days=30))
    pipeline.status = "running"
    return pipeline


def future(hours):
    data = make_weather(days=34)
    return data.iloc[720:720 + hours]


def test_step_updates_history_stats_and_subscribers(pipeline):
    queue = pipeline.subscribe()
    live = future(5).copy()
    live.iloc[3, 0] += 15.0

    async def run():
        for timestamp, row in live.iterrows():
            await pipeline.step(timestamp, row.to_dict())

    asyncio.run(run())

    assert pipeline.readings == 5 and len(pipeline.history) == 5
    assert pipeline.anomalies >= 1 and pipeline.dispatcher.sent == 1
    messages = [queue.get_nowait() for _ in range(queue.qsize())]
    assert len(messages) == 5
    alerting = [m for m in messages if m["alert"]]
    assert alerting and alerting[0]["reading"]["is_anomaly"]


def test_history_is_bounded(pipeline):
    async def run():
        for timestamp, row in future(24 * 3).iterrows():
            await pipeline.step(timestamp, row.to_dict())

    asyncio.run(run())

    assert pipeline.readings == 72
    assert len(pipeline.history) == 50   # dashboard.history_points in the test config


def test_slow_subscriber_is_dropped_instead_of_blocking(pipeline):
    queue = pipeline.subscribe()
    for _ in range(queue.maxsize + 1):
        pipeline._publish({"type": "status"})

    assert queue not in pipeline._subscribers


def test_injected_faults_are_tracked_against_detections(pipeline):
    live = future(10).copy()
    live.iloc[4, 0] += 15.0
    pipeline.faults = [{
        "kind": "spike", "channel": "temperature",
        "start": live.index[4].isoformat(), "end": live.index[4].isoformat(),
        "detect_by": live.index[6].isoformat(), "seen": False, "detected": False,
    }]

    async def run():
        for timestamp, row in live.iterrows():
            await pipeline.step(timestamp, row.to_dict())

    asyncio.run(run())

    assert pipeline.stats()["stats"]["faults_seen"] == 1
    assert pipeline.stats()["stats"]["faults_caught"] == 1


def test_unknown_mode_is_rejected(config):
    config["data_source"]["mode"] = "carrier-pigeon"

    with pytest.raises(ValueError, match="mode"):
        Pipeline(config).prepare()


def test_dashboard_serves_page_state_and_webhook(config, pipeline):
    asyncio.run(pipeline.step(future(1).index[0], future(1).iloc[0].to_dict()))

    with TestClient(create_app(config, pipeline=pipeline, run_pipeline=False)) as client:
        page = client.get("/")
        state = client.get("/api/state").json()
        hook = client.post("/api/webhook-demo", json={"source": "anomaly-engine"})

        assert page.status_code == 200 and "Anomaly Engine" in page.text
        assert state["status"] == "running"
        assert state["channels"] == ["temperature", "relative_humidity"]
        assert len(state["history"]) == 1 and state["stats"]["readings"] == 1
        assert state["thresholds"]["z_score"] == 12.0
        assert hook.json() == {"ok": True, "received": 1}
        assert client.get("/api/alerts").json() == []


def test_websocket_receives_readings(config, pipeline):
    with TestClient(create_app(config, pipeline=pipeline, run_pipeline=False)) as client:
        with client.websocket_connect("/ws") as websocket:
            reading = future(1)
            client.portal.call(pipeline.step, reading.index[0], reading.iloc[0].to_dict())
            message = websocket.receive_json()

    assert message["type"] == "reading"
    assert message["reading"]["values"]["temperature"] == pytest.approx(reading.iloc[0]["temperature"])
    assert message["stats"]["readings"] == 1


def test_replay_source_yields_every_row_in_order():
    frame = future(6)

    async def collect():
        return [item async for item in replay_source(frame, readings_per_second=0)]

    items = asyncio.run(collect())

    assert [timestamp for timestamp, _ in items] == list(frame.index)
    assert items[0][1] == frame.iloc[0].to_dict()


def test_live_source_yields_only_new_readings_and_survives_errors():
    frame = future(6)
    calls = {"count": 0}

    def fake_fetch(latitude, longitude, past_days):
        calls["count"] += 1
        if calls["count"] == 2:
            raise WeatherDataError("temporary outage")
        return frame.iloc[:3 + calls["count"]]   # the feed grows by one row per poll

    async def collect():
        items = []
        async for item in live_source(1.0, 2.0, poll_interval_seconds=0, after=frame.index[2], fetch=fake_fetch):
            items.append(item)
            if len(items) == 3:
                break
        return items

    items = asyncio.run(collect())

    # Rows up to `after` are skipped, the failed poll is retried, and nothing repeats.
    assert [timestamp for timestamp, _ in items] == list(frame.index[3:6])


def test_snapshot_reports_the_reference_only_when_it_is_in_use(config, pipeline):
    # No reference configured: the dashboard is told to hide the reference chart.
    snapshot = pipeline.snapshot()
    assert snapshot["thresholds"]["reference"] is None
    assert snapshot["source"]["reference"] is None

    config["data_source"]["reference"] = {"name": "neighbour", "latitude": 1.1, "longitude": 2.1}
    config["detection"]["reference_threshold"] = 7.0
    with_reference = Pipeline(config)
    history = make_weather(days=34)
    neighbour = make_weather(days=34, seed=1)
    history = history.assign(temperature_ref=neighbour["temperature"],
                             relative_humidity_ref=neighbour["relative_humidity"])
    with_reference.engine.fit(history.iloc[:720])

    async def run():
        for timestamp, row in history.iloc[720:725].iterrows():
            await with_reference.step(timestamp, row.to_dict())

    asyncio.run(run())

    snapshot = with_reference.snapshot()
    assert snapshot["thresholds"]["reference"] == 7.0
    assert snapshot["source"]["reference"] == "neighbour"
    latest = snapshot["history"][-1]
    assert set(latest["reference_values"]) == {"temperature", "relative_humidity"}
    assert latest["reference_scores"]["temperature"] is not None
