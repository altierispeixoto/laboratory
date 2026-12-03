"""Smoke eval: run the harness end to end on a bundled fixture with a trivial baseline.

``labkit-smoke [--out DIR]`` exits non-zero if the harness does not produce a valid summary.
It is what CI runs; it needs no GPU and no data download.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from importlib.resources import files
from pathlib import Path

from labkit.harness import load_jsonl, run_eval


def majority_baseline(train_targets: list[str]):
    label = Counter(train_targets).most_common(1)[0][0]
    return lambda _input: label


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: a temp dir)")
    args = parser.parse_args(argv)

    fixture = files("labkit") / "fixtures" / "smoke.jsonl"
    examples = load_jsonl(str(fixture))
    predictor = majority_baseline([e["target"] for e in examples])

    out = args.out or Path(tempfile.mkdtemp(prefix="labkit-smoke-"))
    result = run_eval(
        examples,
        predictor,
        metrics=["accuracy", "macro_f1"],
        out_dir=out,
        seed=0,
        slice_by=["subject"],
        run_name="labkit-smoke",
    )

    summary = json.loads((out / "summary.json").read_text())
    lines = (out / "predictions.jsonl").read_text().splitlines()
    ok = (
        len(lines) == result.n_examples == len(examples)
        and all(0.0 <= v <= 1.0 for v in summary["metrics"].values())
        and "git_sha" in summary["metadata"]
        and set(summary["slices"]["subject"]) == {str(e["subject"]) for e in examples}
    )
    print(json.dumps({"ok": ok, "out_dir": str(out), "metrics": summary["metrics"]}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
