"""Placeholder test: the build environment resolves and labkit is importable."""

import labkit


def test_labkit_available():
    assert "accuracy" in labkit.available_metrics()
    assert labkit.data_dir("capstone-sensor-agent").name == "capstone-sensor-agent"
