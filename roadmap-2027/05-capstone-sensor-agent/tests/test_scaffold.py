"""Placeholder test: the build environment resolves and labkit is importable."""

import labkit


def test_labkit_available():
    assert "accuracy" in labkit.available_metrics()
    assert labkit.data_dir("05-capstone-sensor-agent").name == "05-capstone-sensor-agent"
