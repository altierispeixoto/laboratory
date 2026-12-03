import random

from labkit.paths import data_dir, roadmap_root
from labkit.runmeta import collect_run_metadata
from labkit.seeding import seed_everything


def test_data_dir_uses_lab_data(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_DATA", str(tmp_path))
    assert data_dir("bird", create=True) == tmp_path / "bird"
    assert (tmp_path / "bird").is_dir()


def test_data_dir_default_is_inside_roadmap(monkeypatch):
    monkeypatch.delenv("LAB_DATA", raising=False)
    assert data_dir() == roadmap_root() / "data"
    assert roadmap_root().name == "roadmap-2027"


def test_run_metadata_has_sha_seed_gpu():
    meta = collect_run_metadata(seed=42, build="labkit")
    assert meta["seed"] == 42 and meta["build"] == "labkit"
    assert meta["git_sha"] is None or len(meta["git_sha"]) == 40
    assert "gpu" in meta


def test_seed_everything_is_reproducible():
    seed_everything(5)
    a = random.random()
    seed_everything(5)
    assert random.random() == a
