"""Every lesson notebook must run top to bottom as a plain script, so a broken lesson fails CI."""

import subprocess
import sys
from pathlib import Path

import pytest

LESSONS = sorted((Path(__file__).resolve().parents[1] / "lessons").glob("*.py"))


def test_lessons_found():
    assert LESSONS, "no lesson notebooks found"


@pytest.mark.parametrize("notebook", LESSONS, ids=[p.stem for p in LESSONS])
def test_lesson_runs_as_script(notebook: Path, tmp_path: Path):
    # Run from a temp dir so marimo caches never land in the repo.
    result = subprocess.run([sys.executable, str(notebook)], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, f"{notebook.name} failed:\n{result.stderr[-4000:]}"
