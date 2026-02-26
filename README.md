# Anomaly Engine

A real-time anomaly detection system that ingests streaming data, detects anomalies using statistical and machine learning methods, triggers alerts, and visualizes results through a live dashboard.

## Project Structure

```
anomaly-engine/
├── src/
│   ├── ingestion/    # Data ingestion from APIs and streams
│   ├── detection/    # Anomaly detection algorithms (z-score, isolation forest)
│   ├── alerts/       # Alert dispatching (webhooks, notifications)
│   └── dashboard/    # Real-time visualization dashboard
├── config.yaml       # Configuration (data sources, thresholds, alert settings)
├── main.py           # Entry point
└── requirements.txt  # Python dependencies
```

## Setup

```bash
pip install -r requirements.txt
python main.py
```

## Configuration

Edit `config.yaml` to set data source URLs, detection thresholds, alert endpoints, and dashboard options.
