"""Benchmark the detectors on real weather with injected sensor faults.

Protocol (no test data is used to choose anything):

* train       2024            clean; the Isolation Forest learns "normal" here
* validation  Jan-Jun 2025    faults injected; thresholds are chosen here
* test        Jul-Dec 2025    faults injected with different seeds; reported

Run with ``python main.py benchmark``. Writes ``results/metrics.json`` and the
figures in ``results/``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.detection.engine import AnomalyEngine
from src.detection.zscore import rolling_zscore
from src.evaluation.metrics import evaluate_flags
from src.ingestion.faults import FAULT_KINDS, apply_fault, inject_faults, FaultEvent
from src.ingestion.weather import CHANNELS, fetch_weather_history, join_reference

ROOT = Path(__file__).resolve().parent.parent.parent
EVENTS_PER_KIND = 8
VALIDATION_SEEDS = range(100, 110)
TEST_SEEDS = range(200, 220)
WARMUP = 200  # rows at the start of a split left clean so every detector is warmed up

RAW_Z_GRID = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
Z_GRID = [4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 25]
CONTAMINATION_GRID = [0.05, 0.03, 0.02, 0.01, 0.007, 0.005, 0.003, 0.002, 0.001, 0.0005]
REFERENCE_GRID = [3, 4, 5, 6, 7, 8, 10, 12, 15]
SPIKE_SIZES = [1, 2, 3, 4, 5, 6, 8, 10]  # deg C

METHODS = {
    "raw_z": "Z-score on raw values (naive baseline)",
    "z": "Z-score on curvature",
    "forest": "Isolation Forest",
    "combined": "Z-score + Isolation Forest",
}
# Added when the config names a reference station.
REFERENCE_METHODS = {
    "reference": "Reference comparison",
    "combined_ref": "All three combined",
}


def split_data(data_frame: pd.DataFrame):
    return data_frame.loc["2024"], data_frame.loc["2025-01":"2025-06"], data_frame.loc["2025-07":"2025-12"]


def score_run(engine: AnomalyEngine, faulty: pd.DataFrame, window: int) -> dict:
    """Continuous scores for every method on one injected series."""
    scored = engine.score_frame(faulty)
    raw = pd.concat(
        [rolling_zscore(faulty[c], window, robust=False).abs() for c in engine.channels], axis=1
    ).max(axis=1)
    scores = {
        "raw_z": raw.to_numpy(),
        "z": scored[[f"z_{c}" for c in engine.channels]].abs().max(axis=1).to_numpy(),
        "forest": scored["forest_score"].to_numpy(),
    }
    if engine.has_reference:
        scores["reference"] = scored[[f"ref_{c}" for c in engine.channels]].abs().max(axis=1).to_numpy()
    return scores


def make_runs(engine, split, seeds, window):
    runs = []
    for seed in seeds:
        faulty, events = inject_faults(split, events_per_kind=EVENTS_PER_KIND, seed=seed, margin=WARMUP)
        runs.append({"faulty": faulty, "events": events, "scores": score_run(engine, faulty, window)})
    return runs


def flags_for(scores: dict, method: str, params: dict) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        if method == "raw_z":
            return scores["raw_z"] > params["z"]
        if method == "z":
            return scores["z"] > params["z"]
        if method == "forest":
            return scores["forest"] > params["forest_threshold"]
        if method == "reference":
            return scores["reference"] > params["reference"]
        flags = (scores["z"] > params["z"]) | (scores["forest"] > params["forest_threshold"])
        if method == "combined_ref":
            flags = flags | (scores["reference"] > params["reference"])
        return flags


def summarise(runs, method, params) -> dict:
    """Mean and spread of the metrics over all injected runs."""
    per_run = [evaluate_flags(flags_for(run["scores"], method, params), run["events"]) for run in runs]
    summary = {}
    for key in ("recall", "precision", "f1", "false_alarms_per_week", "flagged_clean_hours_per_week"):
        values = np.array([m[key] for m in per_run], dtype=float)
        if np.isnan(values).all():      # precision is undefined when nothing was flagged in any run
            summary[key], summary[f"{key}_std"] = None, None
            continue
        summary[key] = float(np.nanmean(values))
        summary[f"{key}_std"] = float(np.nanstd(values))
    delays = [m["median_delay_hours"] for m in per_run if m["median_delay_hours"] is not None]
    summary["median_delay_hours"] = float(np.median(delays)) if delays else None
    summary["recall_by_kind"] = {
        kind: float(np.mean([m["recall_by_kind"][kind] for m in per_run])) for kind in FAULT_KINDS
    }
    return summary


def candidate_params(engine, method):
    if method == "raw_z":
        return [{"z": z} for z in RAW_Z_GRID]
    if method == "z":
        return [{"z": z} for z in Z_GRID]
    forest = [{"contamination": c, "forest_threshold": engine.threshold_for(c)} for c in CONTAMINATION_GRID]
    if method == "forest":
        return forest
    if method == "reference":
        return [{"reference": r} for r in REFERENCE_GRID]
    pairs = [{"z": z, **f} for z in Z_GRID for f in forest]
    if method == "combined":
        return pairs
    return [{**pair, "reference": r} for pair in pairs for r in REFERENCE_GRID]


def spike_sensitivity(engine, test, operating_points, window, per_size=40) -> dict:
    """
    Recall on temperature spikes of a fixed size, to show where detection starts.
    "combined" is the shipped configuration: all three detectors when there is a reference.
    """
    shipped = "combined_ref" if "combined_ref" in operating_points else "combined"
    slot = (len(test) - WARMUP) // per_size
    result = {method: [] for method in ("z", "forest", "combined")}
    for size in SPIKE_SIZES:
        rng = np.random.default_rng(7)   # same positions and signs for every size
        faulty = test.copy()
        faulty["temperature"] = faulty["temperature"].astype(float)
        events: list[FaultEvent] = []
        for i in range(per_size):
            start = WARMUP + i * slot + int(rng.integers(0, slot - 48))
            sign = float(rng.choice([-1.0, 1.0]))
            events.append(apply_fault(faulty, "spike", "temperature", start, 1, rng, magnitude=sign * size))
        scores = score_run(engine, faulty, window)
        for method in result:
            name = shipped if method == "combined" else method
            flags = flags_for(scores, name, operating_points[name])
            result[method].append(evaluate_flags(flags, events)["recall"])
    return {"sizes_deg_c": SPIKE_SIZES, "recall": result}


def run_benchmark(config: dict, output_dir: str | Path = ROOT / "results") -> dict:
    source = config["data_source"]
    detection = config["detection"]
    window = detection["window_size"]

    data = fetch_weather_history(source["latitude"], source["longitude"], "2024-01-01", "2025-12-31",
                                 cache_path=ROOT / "data" / "benchmark_2024_2025.csv")
    reference = source.get("reference")
    methods = dict(METHODS)
    if reference:
        data = join_reference(data, fetch_weather_history(
            reference["latitude"], reference["longitude"], "2024-01-01", "2025-12-31",
            cache_path=ROOT / "data" / "benchmark_reference_2024_2025.csv"))
        methods.update(REFERENCE_METHODS)
    train, validation, test = split_data(data)

    # The reference threshold given here only switches the detector on; the grid below sets it.
    engine = AnomalyEngine(CHANNELS, window_size=window,
                           n_estimators=detection["isolation_forest"]["n_estimators"],
                           reference_threshold=REFERENCE_GRID[0] if reference else None).fit(train)

    print("Scoring validation runs...")
    validation_runs = make_runs(engine, validation, VALIDATION_SEEDS, window)
    print("Scoring test runs...")
    test_runs = make_runs(engine, test, TEST_SEEDS, window)

    results = {"methods": {}, "curves": {}}
    operating_points = {}
    for method in methods:
        candidates = candidate_params(engine, method)
        best = max(candidates, key=lambda p: summarise(validation_runs, method, p)["f1"])
        operating_points[method] = best
        results["methods"][method] = {
            "label": methods[method],
            "chosen_on_validation": best,
            "validation": summarise(validation_runs, method, best),
            "test": summarise(test_runs, method, best),
        }
        if not method.startswith("combined"):
            results["curves"][method] = [
                {**params, **{k: v for k, v in summarise(test_runs, method, params).items()
                              if k in ("recall", "false_alarms_per_week", "precision",
                                       "flagged_clean_hours_per_week")}}
                for params in candidates
            ]
        test_summary = results["methods"][method]["test"]
        print(f"{methods[method]:42s} {best}  test: recall={test_summary['recall']:.2f} "
              f"precision={test_summary['precision']:.2f} f1={test_summary['f1']:.2f} "
              f"false alarms/week={test_summary['false_alarms_per_week']:.2f}")

    # The config ships with its own thresholds; report them too so the README can't drift from the code.
    configured = {
        "z": detection["z_score_threshold"],
        "contamination": detection["isolation_forest"]["contamination"],
        "forest_threshold": engine.threshold_for(detection["isolation_forest"]["contamination"]),
    }
    shipped = "combined"
    if reference and detection.get("reference_threshold") is not None:
        configured["reference"] = detection["reference_threshold"]
        shipped = "combined_ref"
    results["configured"] = {"method": shipped, "params": configured,
                             "test": summarise(test_runs, shipped, configured)}

    results["spike_sensitivity"] = spike_sensitivity(engine, test, operating_points, window)
    results["protocol"] = {
        "location": {"latitude": source["latitude"], "longitude": source["longitude"]},
        "reference": reference,
        "train": [str(train.index[0]), str(train.index[-1])],
        "validation": [str(validation.index[0]), str(validation.index[-1])],
        "test": [str(test.index[0]), str(test.index[-1])],
        "events_per_run": EVENTS_PER_KIND * len(FAULT_KINDS),
        "validation_runs": len(VALIDATION_SEEDS),
        "test_runs": len(TEST_SEEDS),
        "test_events_total": EVENTS_PER_KIND * len(FAULT_KINDS) * len(TEST_SEEDS),
    }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2))

    from src.evaluation.plots import make_figures
    make_figures(results, engine, test_runs[0], operating_points, output)
    print(f"Wrote {output / 'metrics.json'} and figures to {output}/")
    return results
