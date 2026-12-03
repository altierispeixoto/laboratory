"""Placeholder test: the build environment resolves and labkit is importable."""

import labkit


def test_labkit_available():
    assert "accuracy" in labkit.available_metrics()
    assert labkit.data_dir("03-vlm-labels").name == "03-vlm-labels"
