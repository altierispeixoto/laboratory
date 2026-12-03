"""Run metadata recorded with every eval: git SHA, seed, GPU, versions, time."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def git_info(cwd: Path | None = None) -> dict[str, Any]:
    sha = _run(["git", "rev-parse", "HEAD"], cwd)
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd)
    return {"git_sha": sha, "git_dirty": bool(status) if sha else None}


def gpu_info() -> dict[str, Any]:
    """Describe the GPU via torch if installed, else nvidia-smi, else report none."""
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            major, minor = torch.cuda.get_device_capability(idx)
            return {
                "gpu": torch.cuda.get_device_name(idx),
                "gpu_capability": f"{major}.{minor}",
                "cuda": torch.version.cuda,
                "torch": torch.__version__,
            }
        return {"gpu": None, "torch": torch.__version__}
    except ImportError:
        pass
    if shutil.which("nvidia-smi"):
        name = _run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"])
        if name:
            first = name.splitlines()[0].split(",")
            return {"gpu": first[0].strip(), "gpu_capability": first[-1].strip() if len(first) > 1 else None}
    return {"gpu": None}


def collect_run_metadata(seed: int | None = None, **extra: Any) -> dict[str, Any]:
    from labkit import __version__

    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        **git_info(),
        **gpu_info(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "labkit": __version__,
    }
    meta.update(extra)
    return meta
