"""Reading sources: async generators that yield ``(timestamp, {channel: value})``."""

import asyncio
import logging

import pandas as pd

from src.ingestion.weather import WeatherDataError, fetch_recent_weather

logger = logging.getLogger(__name__)


async def replay_source(data_frame: pd.DataFrame, readings_per_second: float = 4.0):
    """Replay a dataframe as if it were arriving live, at a fixed speed."""
    delay = 1.0 / readings_per_second if readings_per_second > 0 else 0.0
    for timestamp, row in data_frame.iterrows():
        yield timestamp, row.to_dict()
        await asyncio.sleep(delay)


async def live_source(latitude: float, longitude: float, poll_interval_seconds: float = 60.0,
                      after: pd.Timestamp | None = None, fetch=fetch_recent_weather):
    """
    Poll Open-Meteo and yield each hourly reading once, as it becomes available.
    Args:
        after: Only yield readings newer than this timestamp.
        fetch: The fetch function (replaced in tests).
    """
    last_seen = after
    while True:
        try:
            recent = await asyncio.to_thread(fetch, latitude, longitude, 2)
            for timestamp, row in recent.iterrows():
                if last_seen is None or timestamp > last_seen:
                    last_seen = timestamp
                    yield timestamp, row.to_dict()
        except (WeatherDataError, OSError) as error:
            # Network trouble is expected on a long-running poller: log and try again.
            logger.warning("Live fetch failed, will retry: %s", error)
        await asyncio.sleep(poll_interval_seconds)
