"""Anomaly Engine - Real-time anomaly detection system."""

import yaml
from pathlib import Path


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    print(f"Anomaly Engine started with config: {config['detection']}")


if __name__ == "__main__":
    main()
