"""Subject-wise splits, so that no person appears in both train and test.

All functions take a sequence of subject ids (one per sample) and return index lists,
so they work with lists, numpy arrays or pandas columns.
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Iterator, Sequence


def _unique_in_order(subjects: Sequence[Hashable]) -> list[Hashable]:
    return list(dict.fromkeys(subjects))


def _indices(subjects: Sequence[Hashable], wanted: set[Hashable]) -> list[int]:
    return [i for i, s in enumerate(subjects) if s in wanted]


def leave_one_subject_out(
    subjects: Sequence[Hashable],
) -> Iterator[tuple[list[int], list[int], Hashable]]:
    """Yield ``(train_idx, test_idx, held_out_subject)`` once per subject."""
    unique = _unique_in_order(subjects)
    if len(unique) < 2:
        raise ValueError("leave-one-subject-out needs at least 2 subjects")
    for held in unique:
        test = _indices(subjects, {held})
        train = [i for i, s in enumerate(subjects) if s != held]
        yield train, test, held


def group_k_fold(
    subjects: Sequence[Hashable], k: int, *, seed: int = 0
) -> Iterator[tuple[list[int], list[int], list[Hashable]]]:
    """Yield ``(train_idx, test_idx, test_subjects)`` for k folds of whole subjects."""
    unique = _unique_in_order(subjects)
    if not 2 <= k <= len(unique):
        raise ValueError(f"k must be between 2 and the number of subjects ({len(unique)}), got {k}")
    shuffled = unique[:]
    random.Random(seed).shuffle(shuffled)
    for fold in range(k):
        held = set(shuffled[fold::k])
        test = _indices(subjects, held)
        train = [i for i, s in enumerate(subjects) if s not in held]
        yield train, test, [s for s in unique if s in held]


def subject_train_test_split(
    subjects: Sequence[Hashable], test_size: float = 0.2, *, seed: int = 0
) -> tuple[list[int], list[int]]:
    """Split whole subjects into train and test; at least one subject lands on each side."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be in (0, 1)")
    unique = _unique_in_order(subjects)
    if len(unique) < 2:
        raise ValueError("need at least 2 subjects to split")
    shuffled = unique[:]
    random.Random(seed).shuffle(shuffled)
    n_test = min(max(1, round(len(unique) * test_size)), len(unique) - 1)
    held = set(shuffled[:n_test])
    return [i for i, s in enumerate(subjects) if s not in held], _indices(subjects, held)


def assert_no_subject_leakage(subjects: Sequence[Hashable], train_idx: Sequence[int], test_idx: Sequence[int]) -> None:
    """Raise if any subject has samples in both train and test."""
    overlap = {subjects[i] for i in train_idx} & {subjects[i] for i in test_idx}
    if overlap:
        raise AssertionError(f"subject leakage between train and test: {sorted(map(str, overlap))}")
