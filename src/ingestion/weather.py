import requests
import pandas as pd

class WeatherDataError(Exception):
    """Exception raised for errors in the weather data."""
    pass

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
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=temperature_2m,relative_humidity_2m&timezone=auto&forecast_hours={hours}"

    get_request = requests.get(url, timeout=10)

    if get_request.status_code != 200:
        raise WeatherDataError(f"Failed to fetch weather data: {get_request.status_code}")

    try:
        weather_data = get_request.json()
    except Exception as e:
        raise WeatherDataError(f"Failed to parse weather data: {e}")

    if "hourly" not in weather_data:
        raise WeatherDataError(f"Missing 'hourly' in weather data")

    if "time" not in weather_data["hourly"]:
        raise WeatherDataError(f"Missing 'time' in weather data")

    if "temperature_2m" not in weather_data["hourly"]:
        raise WeatherDataError(f"Missing 'temperature_2m' in weather data")

    if "relative_humidity_2m" not in weather_data["hourly"]:
        raise WeatherDataError(f"Missing 'relative_humidity_2m' in weather data")

    hourly_data = weather_data["hourly"]
    temperature_data = hourly_data["temperature_2m"]
    relative_humidity_data = hourly_data["relative_humidity_2m"]
    time_data = hourly_data["time"]

    data_frame = pd.DataFrame({
        "temperature": temperature_data,
        "relative_humidity": relative_humidity_data,
        "timestamp": pd.to_datetime(time_data)
    })
    data_frame = data_frame.set_index("timestamp")

    return data_frame