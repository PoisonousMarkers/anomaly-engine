import numpy as np
import pandas as pd
import pytest


def make_weather(days=30, seed=0):
    """Synthetic hourly weather: a daily cycle plus noise, rounded like a real sensor feed."""
    rng = np.random.default_rng(seed)
    hours = days * 24
    index = pd.date_range("2025-01-01", periods=hours, freq="h", name="timestamp")
    cycle = np.sin(2 * np.pi * (np.arange(hours) % 24) / 24)
    return pd.DataFrame({
        "temperature": np.round(15 + 5 * cycle + rng.normal(0, 0.4, hours), 1),
        "relative_humidity": np.round(60 - 15 * cycle + rng.normal(0, 2.0, hours)),
    }, index=index)


@pytest.fixture
def weather():
    return make_weather()


@pytest.fixture
def config():
    return {
        "data_source": {"name": "test", "latitude": 1.0, "longitude": 2.0, "mode": "replay"},
        "detection": {"z_score_threshold": 12.0, "window_size": 100,
                      "isolation_forest": {"contamination": 0.002, "n_estimators": 50}},
        "alerts": {"enabled": True, "webhook_url": None, "cooldown_seconds": 21600},
        "dashboard": {"host": "127.0.0.1", "port": 8050, "history_points": 50},
    }
