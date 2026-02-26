import pytest
import pandas as pd
import numpy as np

from src.detection.detector import detect_anomalies


def make_normal_data(rows=50):
    """Generate a DataFrame of tightly clustered normal data."""
    np.random.seed(42)
    return pd.DataFrame({
        "temperature": np.random.normal(loc=20.0, scale=1.0, size=rows),
        "humidity": np.random.normal(loc=60.0, scale=2.0, size=rows),
    })


def test_returns_dataframe_with_anomaly_column():
    df = make_normal_data()
    result = detect_anomalies(df)

    assert isinstance(result, pd.DataFrame)
    assert "anomaly" in result.columns


def test_anomaly_column_values_are_1_or_neg1():
    df = make_normal_data()
    result = detect_anomalies(df)

    assert set(result["anomaly"].unique()).issubset({1, -1})


def test_original_columns_preserved():
    df = make_normal_data()
    result = detect_anomalies(df)

    assert "temperature" in result.columns
    assert "humidity" in result.columns


def test_row_count_unchanged():
    df = make_normal_data(30)
    result = detect_anomalies(df)

    assert len(result) == 30


def test_detects_obvious_outlier():
    df = make_normal_data(50)
    # inject a point far outside the normal cluster
    df.loc[len(df)] = [999.0, 999.0]

    result = detect_anomalies(df, contamination=0.05)

    assert result.iloc[-1]["anomaly"] == -1


def test_contamination_affects_count():
    df = make_normal_data(100)

    result_low = detect_anomalies(df.copy(), contamination=0.01)
    result_high = detect_anomalies(df.copy(), contamination=0.2)

    anomalies_low = (result_low["anomaly"] == -1).sum()
    anomalies_high = (result_high["anomaly"] == -1).sum()

    assert anomalies_high > anomalies_low


def test_empty_dataframe_raises():
    df = pd.DataFrame()

    with pytest.raises(ValueError, match="empty"):
        detect_anomalies(df)


def test_no_numeric_columns_raises():
    df = pd.DataFrame({"name": ["alice", "bob", "charlie"]})

    with pytest.raises(ValueError, match="no numeric"):
        detect_anomalies(df)


def test_ignores_non_numeric_columns():
    df = make_normal_data(30)
    df["label"] = "sunny"

    result = detect_anomalies(df)

    assert "label" in result.columns
    assert "anomaly" in result.columns


def test_results_are_reproducible():
    df = make_normal_data(50)

    result1 = detect_anomalies(df.copy())
    result2 = detect_anomalies(df.copy())

    assert list(result1["anomaly"]) == list(result2["anomaly"])
