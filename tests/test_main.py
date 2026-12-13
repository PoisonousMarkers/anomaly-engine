from pathlib import Path

import pytest

import main

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


@pytest.fixture
def no_logging(monkeypatch):
    calls = []
    monkeypatch.setattr(main, "setup_logging", lambda config: calls.append(config))
    return calls


def test_load_config_has_required_keys():
    config = main.load_config(str(CONFIG_PATH))

    source = config["data_source"]
    assert isinstance(source["latitude"], (int, float))
    assert isinstance(source["longitude"], (int, float))
    assert source["mode"] in ("replay", "live")

    detection = config["detection"]
    assert detection["z_score_threshold"] > 0
    assert detection["window_size"] > 0
    assert "contamination" in detection["isolation_forest"]
    assert "n_estimators" in detection["isolation_forest"]

    assert isinstance(config["alerts"], dict)
    assert isinstance(config["dashboard"]["host"], str)
    assert isinstance(config["dashboard"]["port"], int)


def test_benchmark_command_calls_run_benchmark(monkeypatch, no_logging):
    import src.evaluation.benchmark as benchmark

    calls = []
    monkeypatch.setattr(benchmark, "run_benchmark", lambda config: calls.append(config))
    monkeypatch.setattr("sys.argv", ["main.py", "benchmark", "--config", str(CONFIG_PATH)])

    main.main()

    assert len(calls) == 1
    assert calls[0]["data_source"]["latitude"] == 43.65


def test_mode_live_overrides_config(monkeypatch, no_logging):
    import uvicorn
    import src.dashboard.app as dashboard_app

    created, served = [], []
    sentinel_app = object()

    def fake_create_app(config):
        created.append(config)
        return sentinel_app

    monkeypatch.setattr(dashboard_app, "create_app", fake_create_app)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: served.append((app, kwargs)))
    monkeypatch.setattr("sys.argv", ["main.py", "--mode", "live", "--config", str(CONFIG_PATH)])

    main.main()

    assert created[0]["data_source"]["mode"] == "live"
    assert no_logging[0]["data_source"]["mode"] == "live"
    app, kwargs = served[0]
    assert app is sentinel_app
    assert kwargs["host"] == "127.0.0.1"
    assert kwargs["port"] == 8050
