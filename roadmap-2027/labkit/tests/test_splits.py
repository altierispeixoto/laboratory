import pytest

from labkit.splits import (
    assert_no_subject_leakage,
    group_k_fold,
    leave_one_subject_out,
    subject_train_test_split,
)

SUBJECTS = ["a", "a", "b", "c", "c", "c", "d", "e", "e"]


def test_loso_covers_every_subject_once_without_leakage():
    held = []
    for train, test, subject in leave_one_subject_out(SUBJECTS):
        assert_no_subject_leakage(SUBJECTS, train, test)
        assert {SUBJECTS[i] for i in test} == {subject}
        assert sorted(train + test) == list(range(len(SUBJECTS)))
        held.append(subject)
    assert held == ["a", "b", "c", "d", "e"]


def test_loso_needs_two_subjects():
    with pytest.raises(ValueError):
        list(leave_one_subject_out(["a", "a"]))


def test_group_k_fold_partitions_subjects():
    seen = []
    for train, test, test_subjects in group_k_fold(SUBJECTS, k=2, seed=1):
        assert_no_subject_leakage(SUBJECTS, train, test)
        assert sorted(train + test) == list(range(len(SUBJECTS)))
        seen.extend(test_subjects)
    assert sorted(seen) == ["a", "b", "c", "d", "e"]


def test_group_k_fold_bad_k():
    with pytest.raises(ValueError):
        list(group_k_fold(SUBJECTS, k=6))


def test_train_test_split_is_deterministic_and_leak_free():
    tr1, te1 = subject_train_test_split(SUBJECTS, 0.4, seed=7)
    tr2, te2 = subject_train_test_split(SUBJECTS, 0.4, seed=7)
    assert (tr1, te1) == (tr2, te2)
    assert_no_subject_leakage(SUBJECTS, tr1, te1)
    assert len({SUBJECTS[i] for i in te1}) == 2
    assert sorted(tr1 + te1) == list(range(len(SUBJECTS)))


def test_train_test_split_keeps_one_subject_each_side():
    tr, te = subject_train_test_split(["a", "b"], 0.99)
    assert tr and te


def test_leakage_detected():
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_subject_leakage(SUBJECTS, [0], [1])
