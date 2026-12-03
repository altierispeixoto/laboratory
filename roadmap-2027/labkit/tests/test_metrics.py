import pytest

from labkit.metrics import available_metrics, get_metric, register_metric


def test_builtins_registered():
    assert {"accuracy", "exact_match", "macro_f1"} <= set(available_metrics())


def test_accuracy():
    assert get_metric("accuracy")([1, 2, 3, 4], [1, 2, 0, 4]) == 0.75


def test_exact_match_normalises_whitespace_and_case():
    assert get_metric("exact_match")(["SELECT  *\nFROM t"], ["select * from t"]) == 1.0


def test_macro_f1_perfect_and_known_value():
    f1 = get_metric("macro_f1")
    assert f1(["a", "b"], ["a", "b"]) == 1.0
    # class a: tp=1 fp=1 fn=0 -> 2/3 ; class b: tp=0 fp=0 fn=1 -> 0 ; mean = 1/3
    assert f1(["a", "a"], ["a", "b"]) == pytest.approx(1 / 3)


def test_length_mismatch_and_empty_raise():
    with pytest.raises(ValueError):
        get_metric("accuracy")([1], [1, 2])
    with pytest.raises(ValueError):
        get_metric("accuracy")([], [])


def test_register_and_duplicate():
    @register_metric("test_always_one")
    def always_one(preds, targets):
        return 1.0

    assert get_metric("test_always_one")([0], [1]) == 1.0
    with pytest.raises(ValueError):
        register_metric("test_always_one")(always_one)


def test_unknown_metric():
    with pytest.raises(KeyError, match="unknown metric"):
        get_metric("nope")
