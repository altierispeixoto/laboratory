"""Metric registry.

A metric is a function ``(predictions, targets) -> float``. Register new ones with
``@register_metric("name")`` so that eval configs can refer to them by name.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

Metric = Callable[[Sequence[Any], Sequence[Any]], float]

_REGISTRY: dict[str, Metric] = {}


def register_metric(name: str, *, overwrite: bool = False) -> Callable[[Metric], Metric]:
    def decorator(fn: Metric) -> Metric:
        if name in _REGISTRY and not overwrite:
            raise ValueError(f"metric {name!r} is already registered")
        _REGISTRY[name] = fn
        return fn

    return decorator


def get_metric(name: str) -> Metric:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown metric {name!r}; available: {available_metrics()}") from None


def available_metrics() -> list[str]:
    return sorted(_REGISTRY)


def _check(predictions: Sequence[Any], targets: Sequence[Any]) -> None:
    if len(predictions) != len(targets):
        raise ValueError(f"length mismatch: {len(predictions)} predictions vs {len(targets)} targets")
    if not targets:
        raise ValueError("cannot compute a metric on zero examples")


@register_metric("accuracy")
def accuracy(predictions: Sequence[Any], targets: Sequence[Any]) -> float:
    _check(predictions, targets)
    return sum(p == t for p, t in zip(predictions, targets, strict=True)) / len(targets)


@register_metric("exact_match")
def exact_match(predictions: Sequence[Any], targets: Sequence[Any]) -> float:
    """String exact match after whitespace normalisation and case folding."""
    _check(predictions, targets)

    def norm(x: Any) -> str:
        return " ".join(str(x).split()).casefold()

    return sum(norm(p) == norm(t) for p, t in zip(predictions, targets, strict=True)) / len(targets)


@register_metric("macro_f1")
def macro_f1(predictions: Sequence[Any], targets: Sequence[Any]) -> float:
    """Unweighted mean F1 over the classes that appear in the targets or predictions."""
    _check(predictions, targets)
    labels = set(targets) | set(predictions)
    scores = []
    for label in labels:
        tp = sum(p == label and t == label for p, t in zip(predictions, targets, strict=True))
        fp = sum(p == label and t != label for p, t in zip(predictions, targets, strict=True))
        fn = sum(p != label and t == label for p, t in zip(predictions, targets, strict=True))
        denom = 2 * tp + fp + fn
        scores.append(2 * tp / denom if denom else 0.0)
    return sum(scores) / len(scores)
