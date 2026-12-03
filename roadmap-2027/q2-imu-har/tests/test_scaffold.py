"""Placeholder test: the build environment resolves and labkit is importable."""

import labkit


def test_labkit_available():
    assert "accuracy" in labkit.available_metrics()
    assert labkit.data_dir("q2-imu-har").name == "q2-imu-har"
