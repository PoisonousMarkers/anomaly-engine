# Anomaly Engine

[![tests](https://github.com/PoisonousMarkers/anomaly-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/PoisonousMarkers/anomaly-engine/actions/workflows/tests.yml)

A real-time anomaly detection system for sensor streams. It ingests weather readings, detects sensor faults with a statistical detector and a machine learning detector running side by side, sends webhook alerts, and shows everything on a live dashboard.

![Live dashboard replaying archived weather with injected sensor faults](docs/dashboard.png)

On held-out data the combined detector catches **96% of spikes and 96% of stuck-sensor faults at about one false alarm every six weeks**. It does not catch slow drift, and the results section explains why.

## What it does

```
 Open-Meteo API ──► ingestion ──► detection engine ──► alert dispatcher ──► webhook
 (live or replay)                 │ rolling z-score                │
                                  │ Isolation Forest               ▼
                                  └──────────────────────► live dashboard (WebSocket)
```

| Stage | What happens | Code |
|---|---|---|
| Ingestion | Hourly temperature and humidity from [Open-Meteo](https://open-meteo.com), either polled live or replayed from the archive at high speed. Replay can inject sensor faults with known ground truth. | `src/ingestion/` |
| Detection | Two detectors score every reading. A reading is anomalous if either fires, and each flag comes with a plain-language reason. | `src/detection/` |
| Alerts | One JSON webhook per fault. A cooldown per detector and channel turns a sensor that is stuck for twenty hours into one alert, not twenty. | `src/alerts/` |
| Dashboard | FastAPI app that pushes each reading to the browser over a WebSocket. Shows the readings, what was flagged, both detector scores against their thresholds, and the alert feed. | `src/dashboard/` |
| Benchmark | Measures the detectors on two years of real data with injected faults, and produces every number and figure below. | `src/evaluation/` |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python main.py                  # replay demo, then open http://127.0.0.1:8050
python main.py --mode live      # poll live weather instead
python main.py benchmark        # reproduce results/
pytest                          # 79 tests
```

The replay demo streams about three months of Toronto weather in about five minutes with faults injected, so there is something to see straight away. Live mode trains on the last 60 days and then scores each new hourly reading as it is published.

## How detection works

Raw weather is dominated by the daily cycle and the season. A detector pointed at raw values mostly learns that cold nights are rare, so both detectors work on signals with that structure removed.

**Rolling z-score on curvature.** For each channel the engine takes the second difference, `x[t] - 2·x[t-1] + x[t-2]`, and scores it against the previous 100 readings using the median and MAD. The second difference is the key choice: a weather front moves the value and it stays moved, which is a large first difference but a small second one, while a sensor spike goes up and comes straight back, which doubles. The baseline window never includes the point being scored, so an outlier cannot inflate its own baseline.

**Isolation Forest on engineered features.** Four features per channel, all backward-looking: curvature, short-term volatility, the length of the current run of identical readings, and the difference from the same hour on the previous three days. The forest is trained on a year of clean history and flags readings that are easy to isolate. In practice it covers what the z-score cannot see, above all a stuck sensor.

**One code path for batch and streaming.** `AnomalyEngine.process()` scores a single new reading by running the same functions as the batch scorer over a rolling buffer. A test asserts that streaming a series one reading at a time gives exactly the flags and scores of scoring it in one pass, so the benchmark numbers describe the live system.

## Results

### Method

Real weather archives carry no fault labels, so the benchmark injects four classic sensor failure modes into real data and keeps the ground truth:

| Fault | What is injected |
|---|---|
| Spike | One reading offset by 5 to 12 °C or 20 to 40 % RH |
| Stuck | The sensor repeats its last value for 8 to 24 hours |
| Noise | Gaussian noise (σ = 2.5 °C or 10 % RH) for 6 to 18 hours |
| Drift | A linear ramp reaching 5 to 10 °C or 20 to 35 % RH over 24 to 48 hours |

Data is hourly Toronto weather for 2024 and 2025. Nothing about the test period is used to choose anything:

- **Train (2024, clean):** the Isolation Forest learns what normal looks like.
- **Validation (Jan to Jun 2025, faults injected):** thresholds are chosen here by best F1.
- **Test (Jul to Dec 2025, faults injected with different seeds):** reported below. 20 runs, 640 fault events in total.

Scoring is per event, not per reading. A fault counts as detected if any reading is flagged while it is active. Flags are grouped into alarms, and an alarm that overlaps no fault is a false alarm. Alarms are capped at 24 hours so a detector cannot hide false alarms by flagging continuously.

### Headline numbers (test set)

| Detector | Faults detected | Alarm precision | F1 | False alarms per week |
|---|---|---|---|---|
| Z-score on raw values (naive baseline) | 65% | 25% | 0.36 | 3.15 |
| Z-score on curvature | 44% | 93% | 0.59 | 0.05 |
| Isolation Forest | 37% | 53% | 0.43 | 0.41 |
| **Combined (shipped configuration)** | **69%** | **86%** | **0.76** | **0.16** |

The two detectors are weak alone and strong together because they fail on different faults:

![Detection rate by fault type](results/recall_by_fault.png)

| Fault | Z-score on curvature | Isolation Forest | Combined |
|---|---|---|---|
| Spike | 96% | 19% | 96% |
| Stuck | 0% | 100% | 96% |
| Noise | 79% | 24% | 79% |
| Drift | 0% | 4% | 2% |

Across the three fault types the system is designed for (spike, stuck, noise), the combined detector catches 91%. The median time to the first flag is about 2 hours: spikes and noise are flagged within a reading or two, and a stuck sensor after about 4 hours, once the run of identical values is longer than anything in the training year.

![Detection rate against false alarms](results/tradeoff.png)

The curves show each detector as its threshold is swept. The naive baseline only reaches a useful detection rate by raising several false alarms a week. The combined point sits well above every single-detector curve at the same false alarm rate.

![Example detections](results/example_detections.png)

![Spike size sensitivity](results/spike_sensitivity.png)

Temperature spikes of 4 °C are caught 95% of the time and spikes of 5 °C or more every time. A 3 °C spike is caught 62% of the time, and below 2 °C a spike is indistinguishable from weather.

### What it does not do

- **Slow drift is not detected (2%).** A ramp of a few tenths of a degree per hour looks exactly like a warm front, and one station has nothing to compare itself against. The naive baseline appears to catch drift (88%) only because at its threshold it flags constantly. Catching drift properly needs a reference: a second sensor, a neighbouring station, or a forecast to compute a residual against. That is the natural next step.
- **The faults are synthetic.** The data is real but the failures are injected, with sizes I chose. The spike sensitivity curve is there so the result does not depend on that choice.
- **One location, one test period.** The ± spread across runs (about ±5 points on detection rate) reflects where faults land, not different weather. Performance in a climate with sharper natural swings could differ.
- **False alarms are measured against injected faults only.** Some of them are abrupt changes in the real data, which a sensor monitor arguably should surface. I did not label those by hand.

## Design decisions

- **Robust statistics for the baseline.** Median and MAD mean a past fault inside the window does not desensitise the detector to the next one. The threshold of 12 looks high for a z-score, but weather curvature is heavy-tailed and the scale estimate is robust, so ordinary weather occasionally exceeds 8.
- **Thresholds chosen on data, stored in config.** `config.yaml` carries the values the validation split selected. The benchmark re-scores the shipped config and writes it to `results/metrics.json`, so the README cannot drift from the code unnoticed.
- **Alert cooldown in stream time.** The cooldown uses the readings' timestamps rather than the wall clock, so it behaves identically live and in a replay running thousands of times faster.
- **The pipeline never blocks on a consumer.** A failing webhook is recorded on the alert and the stream carries on. A dashboard client that cannot keep up is dropped and reconnects.
- **Every flag has a reason.** The z-score names the channel and the jump. The forest names the feature furthest outside its normal range, for example "relative_humidity shows the same value 9 readings in a row (stuck sensor?)".

## Configuration

Everything is in `config.yaml`: the location, replay or live mode, replay speed and fault injection, detector thresholds, the webhook URL and cooldown, and the dashboard host and port. The default webhook points at the dashboard's own demo receiver so alerts show as delivered out of the box. If you change the dashboard port, change the webhook URL to match, or point it at a real endpoint.

## Project structure

```
anomaly-engine/
├── main.py                  # CLI: run | benchmark
├── config.yaml
├── src/
│   ├── ingestion/           # Open-Meteo client, replay and live sources, fault injection
│   ├── detection/           # rolling z-score, features, AnomalyEngine
│   ├── alerts/              # webhook dispatcher with cooldown
│   ├── dashboard/           # FastAPI app and the single-page dashboard
│   ├── evaluation/          # event-level metrics, benchmark, figures
│   └── pipeline.py          # wires source, engine, alerts and subscribers together
├── tests/                   # 79 tests, no network needed
├── data/                    # cached benchmark data, so results are reproducible offline
└── results/                 # metrics.json and the figures above
```

## Data

Weather data by [Open-Meteo](https://open-meteo.com), licensed under CC BY 4.0.
