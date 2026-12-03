"""Placeholder test: the build environment resolves and labkit is importable."""

import labkit


def test_labkit_available():
    assert "accuracy" in labkit.available_metrics()
    assert labkit.data_dir("q1-text2sql").name == "q1-text2sql"
