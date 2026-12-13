"""Anomaly Engine - Real-time anomaly detection system.

    python main.py              start the pipeline and the live dashboard
    python main.py benchmark    reproduce the results in results/
"""

import argparse
import logging
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent


def load_config(config_path: str | Path = ROOT / "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_logging(config: dict):
    settings = config.get("logging", {})
    handlers = [logging.StreamHandler()]
    if settings.get("file"):
        handlers.append(logging.FileHandler(settings["file"]))
    logging.basicConfig(
        level=getattr(logging, settings.get("level", "INFO")),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )


def main():
    parser = argparse.ArgumentParser(description="Real-time anomaly detection for sensor streams.")
    parser.add_argument("command", nargs="?", default="run", choices=["run", "benchmark"],
                        help="run: pipeline and dashboard (default). benchmark: evaluate the detectors.")
    parser.add_argument("--config", default=ROOT / "config.yaml", help="Path to the config file.")
    parser.add_argument("--mode", choices=["replay", "live"], help="Override data_source.mode.")
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    if arguments.mode:
        config["data_source"]["mode"] = arguments.mode
    setup_logging(config)

    if arguments.command == "benchmark":
        from src.evaluation.benchmark import run_benchmark
        run_benchmark(config)
        return

    import uvicorn
    from src.dashboard.app import create_app

    dashboard = config["dashboard"]
    print(f"Anomaly Engine dashboard: http://{dashboard['host']}:{dashboard['port']}  "
          f"(mode: {config['data_source']['mode']})")
    uvicorn.run(create_app(config), host=dashboard["host"], port=dashboard["port"], log_level="warning")


if __name__ == "__main__":
    main()
