import asyncio
import json

import httpx
import pandas as pd

from src.alerts.dispatcher import AlertDispatcher
from src.detection.engine import Detection


def detection(hour, anomaly=True, detectors=("z_score",), channels=("temperature",)):
    return Detection(
        timestamp=pd.Timestamp("2025-01-01") + pd.Timedelta(hours=hour),
        values={"temperature": 21.5, "relative_humidity": 40.0},
        z_scores={"temperature": 14.2, "relative_humidity": 0.3},
        forest_score=0.5,
        is_anomaly=anomaly,
        detectors=list(detectors) if anomaly else [],
        channels=list(channels) if anomaly else [],
        reasons=["temperature changed abruptly"] if anomaly else [],
    )


def dispatcher_with(handler, **kwargs):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return AlertDispatcher(webhook_url="http://alerts.test/hook", client=client, **kwargs)


def test_anomaly_posts_json_to_the_webhook():
    received = []

    def handler(request):
        received.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True})

    dispatcher = dispatcher_with(handler)
    alert = asyncio.run(dispatcher.handle(detection(0)))

    assert alert["delivery"] == "delivered"
    assert alert["detectors"] == ["z_score"]
    assert received[0]["source"] == "anomaly-engine"
    assert received[0]["values"]["temperature"] == 21.5
    assert received[0]["reasons"] == ["temperature changed abruptly"]


def test_normal_reading_sends_nothing():
    calls = []
    dispatcher = dispatcher_with(lambda request: calls.append(request) or httpx.Response(200))

    assert asyncio.run(dispatcher.handle(detection(0, anomaly=False))) is None
    assert calls == [] and dispatcher.sent == 0


def test_cooldown_turns_a_long_fault_into_one_alert():
    dispatcher = dispatcher_with(lambda request: httpx.Response(200), cooldown_seconds=6 * 3600)

    async def run():
        return [await dispatcher.handle(detection(hour)) for hour in range(20)]

    alerts = asyncio.run(run())

    # Twenty consecutive anomalous hours: each repeat restarts the quiet period.
    assert alerts[0] is not None and all(alert is None for alert in alerts[1:])
    assert dispatcher.sent == 1 and dispatcher.suppressed == 19


def test_alerts_again_once_the_cooldown_has_passed():
    dispatcher = dispatcher_with(lambda request: httpx.Response(200), cooldown_seconds=6 * 3600)

    async def run():
        return [await dispatcher.handle(detection(hour)) for hour in (0, 3, 9)]

    first, repeat, later = asyncio.run(run())

    assert first is not None and repeat is None and later is not None
    assert later["id"] == 2


def test_cooldown_is_per_detector_and_channel():
    dispatcher = dispatcher_with(lambda request: httpx.Response(200), cooldown_seconds=6 * 3600)

    async def run():
        return [
            await dispatcher.handle(detection(0)),
            await dispatcher.handle(detection(1, channels=("relative_humidity",))),
            await dispatcher.handle(detection(2, detectors=("isolation_forest",))),
            await dispatcher.handle(detection(3)),
        ]

    alerts = asyncio.run(run())

    assert [alert is not None for alert in alerts] == [True, True, True, False]


def test_webhook_failure_is_recorded_not_raised():
    def handler(request):
        raise httpx.ConnectError("connection refused")

    dispatcher = dispatcher_with(handler)
    alert = asyncio.run(dispatcher.handle(detection(0)))

    assert alert["delivery"] == "failed: ConnectError"
    assert dispatcher.sent == 1


def test_http_error_status_counts_as_failed():
    dispatcher = dispatcher_with(lambda request: httpx.Response(500))

    assert asyncio.run(dispatcher.handle(detection(0)))["delivery"] == "failed: HTTPStatusError"


def test_disabled_or_webhookless_dispatcher():
    disabled = AlertDispatcher(webhook_url="http://alerts.test/hook", enabled=False)
    local = AlertDispatcher(webhook_url=None)

    assert asyncio.run(disabled.handle(detection(0))) is None
    assert asyncio.run(local.handle(detection(0)))["delivery"] == "local only"
    assert len(local.alerts) == 1


def test_cooldown_keys_follow_the_actual_detector_channel_pairs():
    dispatcher = dispatcher_with(lambda request: httpx.Response(200), cooldown_seconds=6 * 3600)
    mixed = detection(0, detectors=("missing", "z_score"), channels=("relative_humidity", "temperature"))
    mixed.hits = [("missing", "relative_humidity"), ("z_score", "temperature")]
    missing_temperature = detection(1, detectors=("missing",), channels=("temperature",))
    missing_temperature.hits = [("missing", "temperature")]

    async def run():
        return [await dispatcher.handle(mixed), await dispatcher.handle(missing_temperature)]

    first, second = asyncio.run(run())

    # A missing temperature reading is a new fault, not a repeat of the first alert.
    assert first is not None and second is not None
