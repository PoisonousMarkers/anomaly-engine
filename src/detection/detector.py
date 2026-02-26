from sklearn.ensemble import IsolationForest
import pandas as pd
import numpy as np

def detect_anomalies(data_frame: pd.DataFrame, contamination: float = 0.05, n_estimators: int = 100):
    """
    Detect anomalies in the data using the Isolation Forest algorithm.
    Args:
        data_frame: The pandas dataframe containing the data.
        contamination: The contamination parameter for the Isolation Forest algorithm.
        n_estimators: The number of estimators for the Isolation Forest algorithm.
    Returns:
        The original dataframe with an additional column "anomaly" indicating if the row is an anomaly.
    """

    if data_frame.empty:
        raise ValueError("Dataframe is empty")

    if data_frame.select_dtypes(include=[np.number]).empty:
        raise ValueError("Dataframe contains no numeric columns")

    numeric_data = data_frame.select_dtypes(include=[np.number])
    isolation_forest = IsolationForest(contamination=contamination, n_estimators=n_estimators, random_state=42)
    isolation_forest.fit(numeric_data)
    anomalies = isolation_forest.predict(numeric_data)

    data_frame["anomaly"] = anomalies == -1
    return data_frame