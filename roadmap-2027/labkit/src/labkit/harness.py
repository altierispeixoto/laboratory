"""A small eval harness: run a predictor over examples, score it, write JSONL results.

Each example is a dict with ``id``, ``input`` and ``target`` (other keys, such as
``subject`` or ``difficulty``, are kept and can be used for slices). The run writes:

* ``<out_dir>/predictions.jsonl``: one line per example (id, prediction, target, latency, error).
* ``<out_dir>/summary.json``: metrics overall and per slice, plus run metadata.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from labkit.metrics import get_metric
from labkit.runmeta import collect_run_metadata
from labkit.seeding import seed_everything

Predictor = Callable[[Any], Any]


@dataclass
class EvalResult:
    metrics: dict[str, float]
    slices: dict[str, dict[str, dict[str, float]]]
    n_examples: int
    n_errors: int
    metadata: dict[str, Any]
    out_dir: Path
    records: list[dict[str, Any]] = field(repr=False, default_factory=list)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _score(metric_names: Sequence[str], records: list[dict[str, Any]]) -> dict[str, float]:
    preds = [r["prediction"] for r in records]
    targets = [r["target"] for r in records]
    return {name: get_metric(name)(preds, targets) for name in metric_names}


def run_eval(
    examples: Iterable[Mapping[str, Any]],
    predictor: Predictor,
    metrics: Sequence[str],
    out_dir: str | Path,
    *,
    seed: int = 0,
    slice_by: Sequence[str] = (),
    run_name: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> EvalResult:
    """Evaluate ``predictor`` on ``examples``; a predictor exception counts as a wrong answer."""
    seed_everything(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for ex in examples:
        start = time.perf_counter()
        error = None
        try:
            prediction = predictor(ex["input"])
        except Exception as exc:
            prediction, error = None, f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - start) * 1000
        extras = {k: v for k, v in ex.items() if k not in {"id", "input", "target"}}
        records.append(
            {
                "id": ex["id"],
                "prediction": prediction,
                "target": ex["target"],
                "latency_ms": round(latency_ms, 3),
                "error": error,
                **extras,
            }
        )
    if not records:
        raise ValueError("no examples to evaluate")

    overall = _score(metrics, records)
    slices: dict[str, dict[str, dict[str, float]]] = {}
    for key in slice_by:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            groups[str(r.get(key))].append(r)
        slices[key] = {value: _score(metrics, rs) | {"n": len(rs)} for value, rs in sorted(groups.items())}

    metadata = collect_run_metadata(seed=seed, run_name=run_name, **dict(extra_metadata or {}))
    n_errors = sum(r["error"] is not None for r in records)

    with (out / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    summary = {
        "metrics": overall,
        "slices": slices,
        "n_examples": len(records),
        "n_errors": n_errors,
        "metadata": metadata,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")

    return EvalResult(overall, slices, len(records), n_errors, metadata, out, records)
