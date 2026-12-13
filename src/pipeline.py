"""Wires the stages together: source -> engine -> alerts -> subscribers."""

import asyncio
import logging
from collections import deque
from pathlib import Path

import pandas as pd

from src.alerts.dispatcher import AlertDispatcher
from src.detection.engine import AnomalyEngine
from src.evaluation.metrics import CONFIRM_HOURS
from src.ingestion.faults import FAULT_KINDS, inject_faults
from src.ingestion.stream import live_source, replay_source
from src.ingestion.weather import (CHANNELS, WeatherDataError, fetch_recent_weather, fetch_weather_history,
                                   join_reference)

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STARTUP_RETRY_SECONDS = 30

LIVE_HISTORY_DAYS = 60
DAYS_PER_INJECTED_FAULT = 4


class Pipeline:
    """Owns the engine, the alert dispatcher and the recent history the dashboard shows."""

    def __init__(self, config: dict):
        self.config = config
        source = config["data_source"]
        detection = config["detection"]
        alerts = config["alerts"]

        self.mode = source["mode"]
        self.engine = AnomalyEngine(
            CHANNELS,
            z_score_threshold=detection["z_score_threshold"],
            window_size=detection["window_size"],
            contamination=detection["isolation_forest"]["contamination"],
            n_estimators=detection["isolation_forest"]["n_estimators"],
            reference_threshold=detection.get("reference_threshold"),
        )
        self.dispatcher = AlertDispatcher(
            webhook_url=alerts.get("webhook_url"),
            cooldown_seconds=alerts.get("cooldown_seconds", 300),
            enabled=alerts.get("enabled", True),
        )
        self.history: deque[dict] = deque(maxlen=config["dashboard"].get("history_points", 720))
        self.faults: list[dict] = []     # ground truth of injected faults (replay mode)
        self.status = "starting"
        self.readings = 0
        self.anomalies = 0
        self._subscribers: set[asyncio.Queue] = set()
        self._source = None

    # --------------------------------------------------------------------- setup

    def prepare(self):
        """Fetch history, train the detectors and build the reading source. Blocking."""
        source = self.config["data_source"]
        latitude, longitude = source["latitude"], source["longitude"]
        reference = source.get("reference")   # optional second station to compare against

        if self.mode == "replay":
            replay = source["replay"]
            def history_for(place):
                # The cache name carries the coordinates, so changing the location refetches.
                name = f"replay_{place['latitude']}_{place['longitude']}_{replay['start_date']}_{replay['end_date']}.csv"
                return fetch_weather_history(place["latitude"], place["longitude"], replay["start_date"],
                                             replay["end_date"], cache_path=DATA_DIR / name)

            frame = history_for(source)
            if reference:
                frame = join_reference(frame, history_for(reference))
            warmup_rows = replay["warmup_days"] * 24
            history, stream = frame.iloc[:warmup_rows], frame.iloc[warmup_rows:]
            if len(stream) == 0:
                raise ValueError("Replay range is shorter than warmup_days: nothing left to stream")
            if replay.get("inject_faults", True):
                per_kind = max(1, len(stream) // (24 * DAYS_PER_INJECTED_FAULT * len(FAULT_KINDS)))
                stream, events = inject_faults(stream, events_per_kind=per_kind,
                                               seed=replay.get("fault_seed", 0), margin=24)
                self.faults = [{
                    "kind": event.kind,
                    "channel": event.channel,
                    "start": stream.index[event.start].isoformat(),
                    "end": stream.index[event.end - 1].isoformat(),
                    # Same rule as the benchmark: flagged while active, or within CONFIRM_HOURS of the start.
                    "detect_by": stream.index[min(max(event.end, event.start + CONFIRM_HOURS), len(stream)) - 1].isoformat(),
                    "seen": False,
                    "detected": False,
                } for event in events]
            self.engine.fit(history)
            self._source = replay_source(stream, replay.get("readings_per_second", 4))
        elif self.mode == "live":
            def fetch(latitude, longitude, past_days):
                frame = fetch_recent_weather(latitude, longitude, past_days)
                if reference:
                    frame = join_reference(frame, fetch_recent_weather(
                        reference["latitude"], reference["longitude"], past_days))
                return frame

            history = fetch(latitude, longitude, LIVE_HISTORY_DAYS)
            self.engine.fit(history)
            self._source = live_source(latitude, longitude, source.get("poll_interval_seconds", 60),
                                       after=history.index[-1], fetch=fetch)
        else:
            raise ValueError(f"Unknown data_source.mode: {self.mode!r} (use 'replay' or 'live')")

    # ----------------------------------------------------------------------- run

    async def run(self):
        """Consume the source until it ends (replay) or forever (live)."""
        try:
            while True:
                try:
                    await asyncio.to_thread(self.prepare)
                    break
                except (WeatherDataError, OSError) as error:
                    if self.mode != "live":
                        raise
                    # A live deployment should outlast a network blip at startup.
                    logger.warning("Could not fetch history, retrying in %ss: %s", STARTUP_RETRY_SECONDS, error)
                    await asyncio.sleep(STARTUP_RETRY_SECONDS)
            self.status = "running"
            self._publish({"type": "status", **self.stats()})
            async for timestamp, values in self._source:
                await self.step(timestamp, values)
            self.status = "finished"
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Pipeline stopped with an error")
            self.status = "error"
        finally:
            self._publish({"type": "status", **self.stats()})
            await self.dispatcher.close()

    async def step(self, timestamp, values: dict) -> dict:
        """Process one reading end to end and notify subscribers."""
        detection = self.engine.process(timestamp, values)
        alert = await self.dispatcher.handle(detection)
        self.readings += 1
        self.anomalies += int(detection.is_anomaly)

        record = detection.to_dict()
        self.history.append(record)
        self._score_against_faults(record)
        if detection.is_anomaly:
            logger.info("Anomaly at %s: %s", record["timestamp"], "; ".join(detection.reasons))
        message = {"type": "reading", "reading": record, "alert": alert, **self.stats()}
        self._publish(message)
        return message

    def _score_against_faults(self, record: dict):
        """Replay mode: track which injected faults have started and which were flagged in time."""
        now = record["timestamp"]
        for fault in self.faults:
            if fault["start"] <= now:
                fault["seen"] = True
                if record["is_anomaly"] and now <= fault["detect_by"]:
                    fault["detected"] = True

    # --------------------------------------------------------------- subscribers

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._subscribers.add(queue)
        return queue

    def is_subscribed(self, queue: asyncio.Queue) -> bool:
        return queue in self._subscribers

    def unsubscribe(self, queue: asyncio.Queue):
        self._subscribers.discard(queue)

    def _publish(self, message: dict):
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(message)
            except asyncio.QueueFull:
                # A client that cannot keep up is dropped rather than slowing the pipeline.
                self._subscribers.discard(queue)

    # --------------------------------------------------------------------- state

    def stats(self) -> dict:
        return {
            "status": self.status,
            "stats": {
                "readings": self.readings,
                "anomalies": self.anomalies,
                "alerts_sent": self.dispatcher.sent,
                "alerts_suppressed": self.dispatcher.suppressed,
                "faults_seen": sum(1 for fault in self.faults if fault["seen"]),
                "faults_caught": sum(1 for fault in self.faults if fault["detected"]),
            },
        }

    def snapshot(self) -> dict:
        """Everything a dashboard needs to draw itself from scratch."""
        source = self.config["data_source"]
        return {
            **self.stats(),
            "mode": self.mode,
            "source": {"name": source.get("name"), "latitude": source["latitude"], "longitude": source["longitude"],
                       "reference": (source.get("reference") or {}).get("name") if self.engine.has_reference else None},
            "channels": self.engine.channels,
            "thresholds": {
                "z_score": self.engine.z_score_threshold,
                "forest": self.engine.forest_threshold,
                "reference": self.engine.reference_threshold if self.engine.has_reference else None,
            },
            "history": list(self.history),
            "history_limit": self.history.maxlen,
            "alerts": list(self.dispatcher.alerts),
            "faults": self.faults,
        }
