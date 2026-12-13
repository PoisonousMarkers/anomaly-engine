"""The detection engine: a rolling z-score and an Isolation Forest, run together.

The two detectors cover different failures. The z-score watches the curvature
(second difference) of each channel and reacts to a spike or a burst of noise
within a reading or two. The Isolation Forest looks at all engineered features
of all channels at once and picks up the patterns a z-score cannot see, above
all a stuck sensor.

``score_frame`` scores a whole dataframe; ``process`` scores one new reading
against a rolling buffer by calling the same code, so batch and streaming
results are identical by construction.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.detection.features import FEATURE_LOOKBACK, VOLATILITY_HOURS, build_features, curvature
from src.detection.zscore import rolling_zscore


@dataclass
class Detection:
    """The engine's verdict on one reading."""
    timestamp: pd.Timestamp
    values: dict
    z_scores: dict = field(default_factory=dict)
    forest_score: float | None = None
    forest_threshold: float | None = None
    is_anomaly: bool = False
    detectors: list = field(default_factory=list)   # which detectors fired
    channels: list = field(default_factory=list)    # which channels they point at
    reasons: list = field(default_factory=list)     # human-readable explanations
    hits: list = field(default_factory=list)        # (detector, channel) pairs behind the flags

    def to_dict(self) -> dict:
        def clean(value):
            if value is None or (isinstance(value, float) and not np.isfinite(value)):
                return None
            return round(float(value), 4)

        return {
            "timestamp": pd.Timestamp(self.timestamp).isoformat(),
            "values": {k: clean(v) for k, v in self.values.items()},
            "z_scores": {k: clean(v) for k, v in self.z_scores.items()},
            "forest_score": clean(self.forest_score),
            "forest_threshold": clean(self.forest_threshold),
            "is_anomaly": bool(self.is_anomaly),
            "detectors": list(self.detectors),
            "channels": list(self.channels),
            "reasons": list(self.reasons),
        }


class AnomalyEngine:
    def __init__(self, channels: list[str], z_score_threshold: float = 3.0, window_size: int = 100,
                 contamination: float = 0.05, n_estimators: int = 100, random_state: int = 42):
        """
        Args:
            channels: Numeric columns to monitor.
            z_score_threshold: Flag a reading when the |z-score| of its step exceeds this.
            window_size: Number of previous readings the z-score baseline uses.
            contamination: Share of the training data the forest may call anomalous;
                it sets the forest's score threshold.
            n_estimators: Number of trees in the Isolation Forest.
        """
        self.channels = list(channels)
        self.z_score_threshold = z_score_threshold
        self.window_size = window_size
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state

        self.forest: IsolationForest | None = None
        self.forest_threshold: float | None = None
        self._feature_center: pd.Series | None = None
        self._feature_scale: pd.Series | None = None
        # Rows needed so the newest reading has a full z-score window and all features.
        self.buffer_size = max(window_size + 3, FEATURE_LOOKBACK + VOLATILITY_HOURS + 2)
        self._buffer = pd.DataFrame(columns=self.channels, dtype=float)

    # ------------------------------------------------------------------ training

    def fit(self, history: pd.DataFrame) -> "AnomalyEngine":
        """Learn what normal looks like from (mostly) clean history and warm up the buffer."""
        features = build_features(history, self.channels).dropna()
        if len(features) < 10:
            raise ValueError(
                f"Not enough history to fit: need at least {FEATURE_LOOKBACK + 10} rows, got {len(history)}"
            )

        self.forest = IsolationForest(n_estimators=self.n_estimators, random_state=self.random_state)
        self.forest.fit(features.to_numpy())
        self._training_scores = -self.forest.score_samples(features.to_numpy())
        self.forest_threshold = self.threshold_for(self.contamination)

        # Robust centre/scale per feature, only used to explain what looked odd.
        self._feature_center = features.median()
        mad = (features - self._feature_center).abs().median()
        self._feature_scale = (1.4826 * mad).replace(0.0, np.nan).fillna(features.std()).replace(0.0, 1.0)

        self._buffer = history[self.channels].astype(float).tail(self.buffer_size).copy()
        return self

    def threshold_for(self, contamination: float) -> float:
        """Forest score above which a reading is flagged, for a given contamination."""
        return float(np.quantile(self._training_scores, 1.0 - contamination))

    # ------------------------------------------------------------------- scoring

    def score_frame(self, data_frame: pd.DataFrame, last_only: bool = False) -> pd.DataFrame:
        """
        Score every row. Returns a frame with ``z_<channel>`` columns,
        ``forest_score`` (higher is more anomalous), the two detector flags and
        the combined ``anomaly`` flag.
        """
        if self.forest is None:
            raise RuntimeError("Call fit() before scoring")

        result = pd.DataFrame(index=data_frame.index)
        for channel in self.channels:
            result[f"z_{channel}"] = rolling_zscore(curvature(data_frame[channel]), window=self.window_size)

        features = build_features(data_frame, self.channels)
        if last_only:
            # Streaming: the rolling signals need the whole buffer, the forest only the newest row.
            result, features = result.iloc[-1:].copy(), features.iloc[-1:]
        complete = features.notna().all(axis=1)
        result["forest_score"] = np.nan
        if complete.any():
            result.loc[complete, "forest_score"] = -self.forest.score_samples(features[complete].to_numpy())

        z_columns = [f"z_{c}" for c in self.channels]
        result["z_flag"] = result[z_columns].abs().max(axis=1) > self.z_score_threshold
        result["forest_flag"] = result["forest_score"] > self.forest_threshold
        result["anomaly"] = result["z_flag"] | result["forest_flag"]

        # For forest flags, name the feature furthest outside its normal range.
        result["forest_feature"] = None
        flagged = result["forest_flag"].to_numpy()
        if flagged.any():
            deviation = ((features[flagged] - self._feature_center) / self._feature_scale).abs()
            result.loc[flagged, "forest_feature"] = deviation.idxmax(axis=1)
        return result

    def flags_by_channel(self, scored: pd.DataFrame) -> pd.DataFrame:
        """Split the flags of a ``score_frame`` result by the channel they point at."""
        by_channel = {}
        for channel in self.channels:
            z_hit = scored[f"z_{channel}"].abs() > self.z_score_threshold
            forest_hit = scored["forest_feature"].map(lambda name: isinstance(name, str) and name.startswith(f"{channel}_"))
            by_channel[channel] = z_hit | forest_hit.astype(bool)
        return pd.DataFrame(by_channel, index=scored.index)

    def process(self, timestamp, values: dict) -> Detection:
        """Score one new reading (streaming). ``values`` maps channel name to value."""
        timestamp = pd.Timestamp(timestamp)
        if len(self._buffer) and timestamp <= self._buffer.index[-1]:
            # The rolling signals assume time order; a late or repeated reading would corrupt them.
            raise ValueError(f"Reading at {timestamp} is not newer than the last one ({self._buffer.index[-1]})")
        reading = {}
        missing = []
        for channel in self.channels:
            value = values.get(channel)
            if value is None or not np.isfinite(float(value)):
                missing.append(channel)
                # Hold the last good value so the rolling features stay defined.
                value = self._buffer[channel].iloc[-1] if len(self._buffer) else np.nan
            reading[channel] = float(value)

        self._buffer.loc[timestamp] = reading
        if len(self._buffer) > self.buffer_size:
            self._buffer = self._buffer.iloc[-self.buffer_size:]

        scored = self.score_frame(self._buffer, last_only=True).iloc[-1]
        detection = Detection(
            timestamp=timestamp,
            values={c: (None if c in missing else reading[c]) for c in self.channels},
            z_scores={c: scored[f"z_{c}"] for c in self.channels},
            forest_score=scored["forest_score"],
            forest_threshold=self.forest_threshold,
        )

        if missing:
            detection.detectors.append("missing")
            detection.channels.extend(missing)
            detection.hits.extend(("missing", channel) for channel in missing)
            detection.reasons.append(f"no reading for {', '.join(missing)}")
        if scored["z_flag"]:
            detection.detectors.append("z_score")
            for channel in self.channels:
                z = scored[f"z_{channel}"]
                if abs(z) > self.z_score_threshold:
                    step = self._buffer[channel].iloc[-1] - self._buffer[channel].iloc[-2]
                    detection.channels.append(channel)
                    detection.hits.append(("z_score", channel))
                    detection.reasons.append(f"{channel} changed abruptly ({step:+.1f} in one step, z = {z:+.1f})")
        if scored["forest_flag"]:
            channel, reason = self._explain_forest(scored["forest_feature"])
            detection.detectors.append("isolation_forest")
            detection.channels.append(channel)
            detection.hits.append(("isolation_forest", channel))
            detection.reasons.append(reason)

        detection.channels = list(dict.fromkeys(detection.channels))
        detection.is_anomaly = bool(detection.detectors)
        return detection

    def _explain_forest(self, name: str) -> tuple[str, str]:
        """Describe the most unusual feature of the newest reading in plain words."""
        features = build_features(self._buffer, self.channels).iloc[-1]
        channel, kind = name.rsplit("_", 1)
        description = {
            "curvature": "a sharp reversal (spike shape)",
            "volatility": "unusually noisy readings" if features[name] > self._feature_center[name]
                          else "unusually smooth readings",
            "flat": f"the same value {int(features[name]) + 1} readings in a row (stuck sensor?)",
            "seasonal": "a value far from the same hour on previous days",
        }[kind]
        return channel, f"unusual pattern: {channel} shows {description}"
