"""Alert dispatching: turn anomalous readings into webhook calls, without flooding.

A stuck sensor is anomalous on every reading for hours. The dispatcher sends
one alert when a (detector, channel) pair first fires and then stays quiet about
that pair until the cooldown has passed. The cooldown is measured in stream
time (the readings' own timestamps), so it behaves the same live and in an
accelerated replay.
"""

import logging
from collections import deque
from itertools import count

import httpx
import pandas as pd

from src.detection.engine import Detection

logger = logging.getLogger(__name__)


class AlertDispatcher:
    def __init__(self, webhook_url: str | None = None, cooldown_seconds: float = 300, enabled: bool = True,
                 client: httpx.AsyncClient | None = None, history: int = 200):
        """
        Args:
            webhook_url: Endpoint that receives a JSON POST per alert. None keeps alerts local.
            cooldown_seconds: Quiet period per (detector, channel) after an alert.
            enabled: Master switch.
            client: Optional httpx client (injected in tests).
            history: How many recent alerts to keep in memory for the dashboard.
        """
        self.webhook_url = webhook_url
        self.cooldown = pd.Timedelta(seconds=cooldown_seconds)
        self.enabled = enabled
        self._client = client
        self._owns_client = client is None
        self._last_sent: dict[tuple[str, str], pd.Timestamp] = {}
        self._ids = count(1)
        self.alerts: deque[dict] = deque(maxlen=history)
        self.sent = 0
        self.suppressed = 0

    def _should_alert(self, detection: Detection) -> bool:
        keys = [tuple(hit) for hit in detection.hits] or \
               [(d, c) for d in detection.detectors for c in (detection.channels or ["*"])]
        timestamp = pd.Timestamp(detection.timestamp)
        fresh = any(
            key not in self._last_sent or timestamp - self._last_sent[key] >= self.cooldown
            for key in keys
        )
        # Every repeat extends the quiet period, so one long fault is one alert.
        for key in keys:
            if fresh or key in self._last_sent:
                self._last_sent[key] = timestamp
        return fresh

    async def handle(self, detection: Detection) -> dict | None:
        """Send an alert for this detection if it warrants one. Returns the alert, or None."""
        if not self.enabled or not detection.is_anomaly:
            return None
        if not self._should_alert(detection):
            self.suppressed += 1
            return None

        alert = {
            "id": next(self._ids),
            "timestamp": pd.Timestamp(detection.timestamp).isoformat(),
            "detectors": list(detection.detectors),
            "channels": list(detection.channels),
            "reasons": list(detection.reasons),
            "values": detection.to_dict()["values"],
            "delivery": await self._deliver(detection),
        }
        self.alerts.append(alert)
        self.sent += 1
        return alert

    async def _deliver(self, detection: Detection) -> str:
        """POST the alert. A failing webhook must never take the pipeline down."""
        if not self.webhook_url:
            return "local only"
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=5.0)
        try:
            response = await self._client.post(self.webhook_url, json={
                "source": "anomaly-engine",
                **detection.to_dict(),
            })
            response.raise_for_status()
            return "delivered"
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            logger.warning("Alert webhook failed: %s", error)
            return f"failed: {type(error).__name__}"

    async def close(self):
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None
