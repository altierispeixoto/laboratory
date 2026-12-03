import json

from labkit.harness import load_jsonl, run_eval
from labkit.smoke import main as smoke_main

EXAMPLES = [
    {"id": 1, "input": "x", "target": "A", "subject": "s1"},
    {"id": 2, "input": "y", "target": "B", "subject": "s1"},
    {"id": 3, "input": "boom", "target": "A", "subject": "s2"},
]


def predictor(x):
    if x == "boom":
        raise RuntimeError("model crashed")
    return "A"


def test_run_eval_writes_jsonl_and_summary(tmp_path):
    result = run_eval(EXAMPLES, predictor, ["accuracy"], tmp_path, seed=3, slice_by=["subject"], run_name="t")

    assert result.metrics == {"accuracy": 1 / 3}
    assert result.n_errors == 1
    assert result.slices["subject"]["s1"] == {"accuracy": 0.5, "n": 2}

    records = load_jsonl(tmp_path / "predictions.jsonl")
    assert [r["id"] for r in records] == [1, 2, 3]
    assert records[2]["error"].startswith("RuntimeError")
    assert records[0]["subject"] == "s1"

    summary = json.loads((tmp_path / "summary.json").read_text())
    meta = summary["metadata"]
    assert meta["seed"] == 3 and meta["run_name"] == "t"
    assert {"git_sha", "git_dirty", "gpu", "python", "timestamp_utc"} <= meta.keys()


def test_smoke_cli(tmp_path, capsys):
    assert smoke_main(["--out", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
