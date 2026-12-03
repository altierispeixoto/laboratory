"""Where data and run outputs live.

Data never goes into git. Set ``LAB_DATA`` to the real location (for example
``~/data/roadmap-2027``). Without it, ``roadmap-2027/data/`` is used, which is gitignored.
"""

from __future__ import annotations

import os
from pathlib import Path

_MARKER = "LOG.md"  # roadmap-2027/LOG.md marks the roadmap root


def roadmap_root() -> Path:
    """Return the roadmap-2027 folder, found from this file or the working directory."""
    candidates = [Path(__file__).resolve(), Path.cwd().resolve()]
    for start in candidates:
        for parent in [start, *start.parents]:
            if parent.name == "roadmap-2027" and (parent / _MARKER).exists():
                return parent
    return Path.cwd().resolve()


def data_dir(*parts: str, create: bool = False) -> Path:
    """Return ``$LAB_DATA/<parts>``, or ``roadmap-2027/data/<parts>`` if LAB_DATA is unset."""
    base = os.environ.get("LAB_DATA")
    root = Path(base).expanduser() if base else roadmap_root() / "data"
    path = root.joinpath(*parts)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def runs_dir(*parts: str, create: bool = False) -> Path:
    """Return ``$LAB_RUNS/<parts>``, or ``roadmap-2027/runs/<parts>`` (gitignored)."""
    base = os.environ.get("LAB_RUNS")
    root = Path(base).expanduser() if base else roadmap_root() / "runs"
    path = root.joinpath(*parts)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path
