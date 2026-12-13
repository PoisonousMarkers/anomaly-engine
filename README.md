# Anomaly Engine

[![tests](https://github.com/PoisonousMarkers/anomaly-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/PoisonousMarkers/anomaly-engine/actions/workflows/tests.yml)

A real-time anomaly detection system for sensor streams. It ingests weather readings, detects sensor faults with three detectors running side by side (a statistical one, a machine learning one, and a comparison against a neighbouring station), sends webhook alerts, and shows everything on a live dashboard.

![Live dashboard replaying archived weather with injected sensor faults](docs/dashboard.png)

On held-out data the three detectors together catch **84% of injected sensor faults at about one false alarm every six weeks**: 92% of spikes, 96% of stuck sensors, 69% of noise bursts and 78% of slow drifts. The first version had no reference station and caught 2% of drifts, and the results section shows what adding one changed, including what it cost.

## What it does

```
 Open-Meteo API ──► ingestion ──► detection engine ──► alert dispatcher ──► webhook
 (live or replay)                 │ rolling z-score                │
 sensor + reference               │ Isolation Forest               ▼
                                  │ reference comparison   live dashboard (WebSocket)
                                  └────────────────────────────────▲
```

| Stage | What happens | Code |
|---|---|---|
| Ingestion | Hourly temperature and humidity from [Open-Meteo](https://open-meteo.com), either polled live or replayed from the archive at high speed. A second, nearby location is fetched alongside as a reference. Replay can inject sensor faults with known ground truth. | `src/ingestion/` |
| Detection | Three detectors score every reading. A reading is anomalous if any of them fires, and each flag comes with a plain-language reason. | `src/detection/` |
| Alerts | One JSON webhook per fault. A cooldown per detector and channel turns a sensor that is stuck for twenty hours into one alert, not twenty. | `src/alerts/` |
| Dashboard | FastAPI app that pushes each reading to the browser over a WebSocket. Shows the readings, what was flagged, every detector score against its threshold, the reference station behind each reading, and the alert feed. | `src/dashboard/` |
| Benchmark | Measures the detectors on two years of real data with injected faults, and produces every number and figure below. | `src/evaluation/` |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python main.py                  # replay demo, then open http://127.0.0.1:8050
python main.py --mode live      # poll live weather instead
python main.py benchmark        # reproduce results/
pytest                          # 90 tests
```

The replay demo trains on a year of Toronto weather, then streams the following three months in about five minutes with faults injected, so there is something to see straight away. Live mode trains on the last 60 days and then scores each new hourly reading as it is published.

## How detection works

Raw weather is dominated by the daily cycle and the season. A detector pointed at raw values mostly learns that cold nights are rare, so every detector works on a signal with that structure removed.

**Rolling z-score on curvature.** For each channel the engine takes the second difference, `x[t] - 2·x[t-1] + x[t-2]`, and scores it against the previous 100 readings using the median and MAD. The second difference is the key choice: a weather front moves the value and it stays moved, which is a large first difference but a small second one, while a sensor spike goes up and comes straight back, which doubles. The baseline window never includes the point being scored, so an outlier cannot inflate its own baseline.

**Isolation Forest on engineered features.** Four features per channel, all backward-looking: curvature, short-term volatility, the length of the current run of identical readings, and the difference from the same hour on the previous three days. The forest is trained on a year of clean history and flags readings that are easy to isolate. In practice it covers what the z-score cannot see, above all a stuck sensor.

**Comparison against a reference station.** A slow drift is invisible to both detectors above, because a ramp of a few tenths of a degree per hour looks exactly like a warm front. The only way to tell them apart is a second opinion, so the engine also reads a nearby station (Toronto Pearson, about 20 km away). It takes the difference between the sensor and the reference, subtracts the median of that difference over the previous week so a constant offset between the two sites does not matter, averages over 12 hours, and divides by a robust scale learned from the training year. Real weather moves both stations together and cancels. A drifting sensor moves alone. The reference is optional: remove it from `config.yaml` and the engine runs with the first two detectors only.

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

Data is hourly Toronto weather for 2024 and 2025, with Toronto Pearson as the reference. Faults are injected into the sensor only, never the reference. Nothing about the test period is used to choose anything:

- **Train (2024, clean):** the Isolation Forest learns what normal looks like, and the reference detector learns how much the two stations normally disagree.
- **Validation (Jan to Jun 2025, faults injected):** thresholds are chosen here by best F1.
- **Test (Jul to Dec 2025, faults injected with different seeds):** reported below. 20 runs, 640 fault events in total.

Scoring is per event, not per reading. A fault counts as detected if any reading is flagged while it is active. Flags are grouped into alarms, and an alarm that overlaps no fault is a false alarm. Alarms are capped at 24 hours so a detector cannot hide false alarms by flagging continuously.

### Headline numbers (test set)

| Detector | Faults detected | Alarm precision | F1 | False alarms per week |
|---|---|---|---|---|
| Z-score on raw values (naive baseline) | 65% | 25% | 0.36 | 3.15 |
| Z-score on curvature | 44% | 93% | 0.59 | 0.05 |
| Isolation Forest | 37% | 53% | 0.43 | 0.41 |
| Reference comparison | 43% | 57% | 0.49 | 0.45 |
| Z-score + Isolation Forest (first version) | 69% | 86% | 0.76 | 0.16 |
| **All three (shipped configuration)** | **84%** | **88%** | **0.86** | **0.15** |

Each detector is weak alone and the combination is strong because they fail on different faults:

![Detection rate by fault type](results/recall_by_fault.png)

| Fault | Z-score on curvature | Isolation Forest | Reference comparison | First version (two detectors) | All three |
|---|---|---|---|---|---|
| Spike | 96% | 19% | 6% | 96% | 92% |
| Stuck | 0% | 100% | 58% | 96% | 96% |
| Noise | 79% | 24% | 9% | 79% | 69% |
| Drift | 0% | 4% | 100% | 2% | 78% |

The single-detector columns use each detector's own best threshold. The combined columns use thresholds chosen jointly, which are stricter, so a combined number can sit below the best single detector for that fault.

**What adding the reference cost.** Drift detection went from 2% to 78% and overall detection from 69% to 84%, at the same false alarm rate. It was not free. With a third detector contributing false alarms, validation chose a stricter z-score threshold (14 instead of 12) to stay inside the same budget, and that lowered spike detection from 96% to 92% and noise from 79% to 69%. The median time to the first flag also rose from about 2 hours to 5, because a drift is only confirmed after it has built up for half a day or more. Spikes and noise are still flagged within a reading or two, and a stuck sensor after about 4 hours.

![Detection rate against false alarms](results/tradeoff.png)

The curves show each detector as its threshold is swept. The naive baseline only reaches a useful detection rate by raising several false alarms a week. Both combined points sit well above every single-detector curve at the same false alarm rate, and the dark point is the gain from the reference.

![Example detections](results/example_detections.png)

![Spike size sensitivity](results/spike_sensitivity.png)

With the shipped thresholds, temperature spikes of 5 °C or more are caught every time and 4 °C spikes 82% of the time. A 3 °C spike is caught 35% of the time, and below 2 °C a spike is indistinguishable from weather. The z-score curve shows what a looser threshold would catch on its own.

### What it does not do

- **Drift needs a reference, and mine is an easy one.** Without the second station drift detection is 2%. Both series here come from the same weather reanalysis, so they agree with each other more closely than two physical sensors would, and the 78% is probably optimistic for real hardware. A fault that hits both stations at once, or a real local effect such as a lake breeze reaching one and not the other, would also confuse it.
- **The reference detector needs a full year of history.** The two stations disagree almost three times as much in May and June as in December. My first demo config trained on 60 days of spring data, learned an inflated scale, and missed every drift in the replay. Training on a year fixed it, and live mode, which trains on the last 60 days, will be less sensitive to drift than the benchmark for the same reason.
- **About one drift in five is still missed.** These are the smaller, slower ramps that stay inside the normal disagreement between the two sites.
- **The faults are synthetic.** The data is real but the failures are injected, with sizes I chose. The spike sensitivity curve is there so the result does not depend on that choice.
- **One location, one test period.** The ± spread across runs (about ±7 points on detection rate) reflects where faults land, not different weather. Performance in a climate with sharper natural swings could differ.
- **False alarms are measured against injected faults only.** Some of them are abrupt changes in the real data, which a sensor monitor arguably should surface. I did not label those by hand.

## Design decisions

- **Robust statistics for the baseline.** Median and MAD mean a past fault inside the window does not desensitise the detector to the next one. The threshold of 14 looks high for a z-score, but weather curvature is heavy-tailed and the scale estimate is robust, so ordinary weather occasionally exceeds 8.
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
│   ├── detection/           # rolling z-score, features, reference comparison, AnomalyEngine
│   ├── alerts/              # webhook dispatcher with cooldown
│   ├── dashboard/           # FastAPI app and the single-page dashboard
│   ├── evaluation/          # event-level metrics, benchmark, figures
│   └── pipeline.py          # wires source, engine, alerts and subscribers together
├── tests/                   # 90 tests, no network needed
├── data/                    # cached benchmark data, so results are reproducible offline
└── results/                 # metrics.json and the figures above
```

## Data

Weather data by [Open-Meteo](https://open-meteo.com), licensed under CC BY 4.0.
