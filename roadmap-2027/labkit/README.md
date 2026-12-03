# labkit

These are the shared utilities every ML Roadmap 2027 build uses. Each build installs labkit as an editable path dependency.

| Module | What it gives you |
|---|---|
| `labkit.harness` | `run_eval(examples, predictor, metrics, out_dir, seed=, slice_by=)` writes `predictions.jsonl` and `summary.json`. A predictor exception counts as a wrong answer and its error is recorded. |
| `labkit.metrics` | A registry, used with `@register_metric("name")` and `get_metric("name")`. Built in: `accuracy`, `exact_match`, `macro_f1`. |
| `labkit.runmeta` | `collect_run_metadata(seed=)` records the git SHA and dirty flag, the seed, the GPU and its compute capability, CUDA/torch, Python and the time. |
| `labkit.splits` | `leave_one_subject_out`, `group_k_fold`, `subject_train_test_split` and `assert_no_subject_leakage`. |
| `labkit.paths` | `data_dir()` returns `$LAB_DATA`, or `roadmap-2027/data/` if unset. `runs_dir()` returns `$LAB_RUNS`, or `roadmap-2027/runs/` if unset. Both default folders are gitignored. |
| `labkit.seeding` | `seed_everything(seed)` seeds random, numpy and torch, whichever are installed. |
| `labkit.tracking` | `log_eval(result, experiment)` logs to local MLflow (needs `uv sync --extra mlflow`). |

```bash
make test    # pytest
make smoke   # end-to-end eval on the bundled fixture (what CI runs)
make lint
```
