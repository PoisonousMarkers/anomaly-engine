from unittest.mock import patch, Mock
import pytest
import pandas as pd

from src.ingestion.weather import fetch_weather_data, WeatherDataError


MOCK_RESPONSE = {
    "hourly": {
        "time": ["2026-02-25T00:00", "2026-02-25T01:00", "2026-02-25T02:00"],
        "temperature_2m": [5.0, 4.2, 3.8],
        "relative_humidity_2m": [80, 85, 90],
    }
}


@patch("src.ingestion.weather.requests.get")
def test_successful_fetch(mock_get):
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = MOCK_RESPONSE
    mock_get.return_value = mock_response

    df = fetch_weather_data(43.65, -79.38, hours=3)

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["temperature", "relative_humidity"]
    assert df.index.name == "timestamp"
    assert len(df) == 3
    assert df["temperature"].iloc[0] == 5.0
    assert df["relative_humidity"].iloc[2] == 90


@patch("src.ingestion.weather.requests.get")
def test_uses_lat_lon_and_hours(mock_get):
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = MOCK_RESPONSE
    mock_get.return_value = mock_response

    fetch_weather_data(35.68, 139.69, hours=12)

    called_url = mock_get.call_args[0][0]
    assert "latitude=35.68" in called_url
    assert "longitude=139.69" in called_url
    assert "forecast_hours=12" in called_url


@patch("src.ingestion.weather.requests.get")
def test_http_error_raises(mock_get):
    mock_response = Mock()
    mock_response.status_code = 500
    mock_get.return_value = mock_response

    with pytest.raises(WeatherDataError, match="500"):
        fetch_weather_data(43.65, -79.38)


@patch("src.ingestion.weather.requests.get")
def test_invalid_json_raises(mock_get):
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.side_effect = ValueError("bad json")
    mock_get.return_value = mock_response

    with pytest.raises(WeatherDataError, match="Failed to parse"):
        fetch_weather_data(43.65, -79.38)


@patch("src.ingestion.weather.requests.get")
def test_missing_hourly_key_raises(mock_get):
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {}
    mock_get.return_value = mock_response

    with pytest.raises(WeatherDataError, match="hourly"):
        fetch_weather_data(43.65, -79.38)


@patch("src.ingestion.weather.requests.get")
def test_missing_temperature_raises(mock_get):
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "hourly": {"time": [], "relative_humidity_2m": []}
    }
    mock_get.return_value = mock_response

    with pytest.raises(WeatherDataError, match="temperature_2m"):
        fetch_weather_data(43.65, -79.38)


@patch("src.ingestion.weather.requests.get")
def test_missing_humidity_raises(mock_get):
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "hourly": {"time": [], "temperature_2m": []}
    }
    mock_get.return_value = mock_response

    with pytest.raises(WeatherDataError, match="relative_humidity_2m"):
        fetch_weather_data(43.65, -79.38)


@patch("src.ingestion.weather.requests.get")
def test_missing_time_raises(mock_get):
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "hourly": {"temperature_2m": [], "relative_humidity_2m": []}
    }
    mock_get.return_value = mock_response

    with pytest.raises(WeatherDataError, match="time"):
        fetch_weather_data(43.65, -79.38)


@patch("src.ingestion.weather.requests.get")
def test_timestamp_index_is_datetime(mock_get):
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = MOCK_RESPONSE
    mock_get.return_value = mock_response

    df = fetch_weather_data(43.65, -79.38)

    assert pd.api.types.is_datetime64_any_dtype(df.index)
