"""Weather ingestion from the Open-Meteo API (https://open-meteo.com, CC BY 4.0).

Three entry points, all returning the same frame shape (a ``timestamp`` index
with ``temperature`` in deg C and ``relative_humidity`` in %):

* ``fetch_weather_data``    - the next N forecast hours
* ``fetch_recent_weather``  - the last N days of hourly data (live mode)
* ``fetch_weather_history`` - a historical date range from the archive (replay
  mode and the benchmark), with an optional on-disk CSV cache
"""

from pathlib import Path

import pandas as pd
import requests

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_FIELDS = "temperature_2m,relative_humidity_2m"
CHANNELS = ["temperature", "relative_humidity"]


class WeatherDataError(Exception):
    """Exception raised for errors in the weather data."""
    pass


def _fetch_hourly(url):
    """GET an Open-Meteo hourly endpoint and return a validated dataframe."""
    get_request = requests.get(url, timeout=30)

    if get_request.status_code != 200:
        raise WeatherDataError(f"Failed to fetch weather data: {get_request.status_code}")

    try:
        weather_data = get_request.json()
    except Exception as e:
        raise WeatherDataError(f"Failed to parse weather data: {e}")

    if "hourly" not in weather_data:
        raise WeatherDataError("Missing 'hourly' in weather data")

    hourly_data = weather_data["hourly"]
    for key in ("time", "temperature_2m", "relative_humidity_2m"):
        if key not in hourly_data:
            raise WeatherDataError(f"Missing '{key}' in weather data")

    data_frame = pd.DataFrame({
        "temperature": hourly_data["temperature_2m"],
        "relative_humidity": hourly_data["relative_humidity_2m"],
        "timestamp": pd.to_datetime(hourly_data["time"]),
    })
    return data_frame.set_index("timestamp")


def fetch_weather_data(lat, lon, hours=24):
    """
    Fetch weather data for a given location and time range.
    Args:
        lat: The latitude of the location.
        lon: The longitude of the location.
        hours: The number of hours to fetch data for.
    Returns:
        A pandas dataframe containing the weather data.
    """
    url = (
        f"{FORECAST_URL}?latitude={lat}&longitude={lon}"
        f"&hourly={HOURLY_FIELDS}&timezone=auto&forecast_hours={hours}"
    )
    return _fetch_hourly(url)


def fetch_recent_weather(lat, lon, past_days=14):
    """Fetch the last ``past_days`` days of hourly data, up to the current hour (UTC)."""
    url = (
        f"{FORECAST_URL}?latitude={lat}&longitude={lon}"
        f"&hourly={HOURLY_FIELDS}&timezone=GMT&past_days={past_days}&forecast_days=1"
    )
    data_frame = _fetch_hourly(url)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    return data_frame[data_frame.index <= now]


def fetch_weather_history(lat, lon, start_date, end_date, cache_path=None):
    """
    Fetch hourly history between two dates (inclusive, ``YYYY-MM-DD``, UTC).
    Args:
        cache_path: Optional CSV path. If it exists it is read instead of
            calling the API; otherwise the download is written to it.
    """
    if cache_path is not None and Path(cache_path).exists():
        return pd.read_csv(cache_path, index_col="timestamp", parse_dates=True)

    url = (
        f"{ARCHIVE_URL}?latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&hourly={HOURLY_FIELDS}&timezone=GMT"
    )
    data_frame = _fetch_hourly(url)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        data_frame.to_csv(cache_path)
    return data_frame


REFERENCE_SUFFIX = "_ref"


def reference_column(channel):
    """Name of the column holding the reference station's value for a channel."""
    return f"{channel}{REFERENCE_SUFFIX}"


def join_reference(primary, reference):
    """
    Put a reference station's readings next to the primary station's.
    Returns the primary frame with one extra ``<channel>_ref`` column per
    channel. Timestamps the reference lacks are left as NaN rather than
    dropped: a gap in the reference must not hide a reading from the detectors.
    """
    joined = primary.copy()
    aligned = reference.reindex(primary.index)
    for channel in CHANNELS:
        joined[reference_column(channel)] = aligned[channel]
    return joined
