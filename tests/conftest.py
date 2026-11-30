from dataclasses import fields

import pytest

from sousvision.tracker import TrackerConfig

TUNING_ENV = (["SOUSVISION_TRACKER_CONFIG", "SOUSVISION_TEXT_TEMPERATURE",
               "SOUSVISION_PROTO_TEMPERATURE"]
              + [f"SOUSVISION_{f.name.upper()}" for f in fields(TrackerConfig)])


@pytest.fixture(autouse=True)
def _no_tuning_env(monkeypatch):
    """Tracker and temperature env vars from the shell must not change test results."""
    for name in TUNING_ENV:
        monkeypatch.delenv(name, raising=False)
