from unittest.mock import Mock, patch

import pandas as pd
import pytest

from src.ingestion.weather import WeatherDataError, fetch_recent_weather, fetch_weather_history

HISTORY_RESPONSE = {
    "hourly": {
        "time": ["2025-05-01T00:00", "2025-05-01T01:00", "2025-05-01T02:00"],
        "temperature_2m": [12.5, 11.9, 11.4],
        "relative_humidity_2m": [70, 74, 78],
    }
}


def ok_response(payload):
    response = Mock()
    response.status_code = 200
    response.json.return_value = payload
    return response


@patch("src.ingestion.weather.requests.get")
def test_recent_url_has_lat_lon_and_past_days(mock_get):
    mock_get.return_value = ok_response(HISTORY_RESPONSE)

    fetch_recent_weather(35.68, 139.69, past_days=7)

    called_url = mock_get.call_args[0][0]
    assert "latitude=35.68" in called_url
    assert "longitude=139.69" in called_url
    assert "past_days=7" in called_url


@patch("src.ingestion.weather.requests.get")
def test_recent_drops_rows_after_current_utc_hour(mock_get):
    mock_get.return_value = ok_response({
        "hourly": {
            "time": ["2020-01-01T00:00", "2020-01-01T01:00", "2099-01-01T00:00"],
            "temperature_2m": [1.0, 2.0, 3.0],
            "relative_humidity_2m": [50, 51, 52],
        }
    })

    df = fetch_recent_weather(43.65, -79.38)

    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    assert len(df) == 2
    assert (df.index <= now).all()
    assert list(df["temperature"]) == [1.0, 2.0]


@patch("src.ingestion.weather.requests.get")
def test_history_url_has_lat_lon_and_dates(mock_get):
    mock_get.return_value = ok_response(HISTORY_RESPONSE)

    fetch_weather_history(43.65, -79.38, "2025-05-01", "2025-05-02")

    called_url = mock_get.call_args[0][0]
    assert "latitude=43.65" in called_url
    assert "longitude=-79.38" in called_url
    assert "start_date=2025-05-01" in called_url
    assert "end_date=2025-05-02" in called_url


@patch("src.ingestion.weather.requests.get")
def test_history_writes_cache_then_reads_it(mock_get, tmp_path):
    mock_get.return_value = ok_response(HISTORY_RESPONSE)
    cache = tmp_path / "nested" / "history.csv"

    first = fetch_weather_history(43.65, -79.38, "2025-05-01", "2025-05-01", cache_path=cache)
    assert cache.exists()
    assert mock_get.call_count == 1

    second = fetch_weather_history(43.65, -79.38, "2025-05-01", "2025-05-01", cache_path=cache)
    assert mock_get.call_count == 1  # served from the cache, no network call

    assert second.index.name == "timestamp"
    assert pd.api.types.is_datetime64_any_dtype(second.index)
    pd.testing.assert_frame_equal(first, second)
    assert list(second.index) == list(first.index)


@patch("src.ingestion.weather.requests.get")
def test_history_http_error_raises_and_writes_no_cache(mock_get, tmp_path):
    response = Mock()
    response.status_code = 503
    mock_get.return_value = response
    cache = tmp_path / "history.csv"

    with pytest.raises(WeatherDataError, match="503"):
        fetch_weather_history(43.65, -79.38, "2025-05-01", "2025-05-02", cache_path=cache)

    assert not cache.exists()
