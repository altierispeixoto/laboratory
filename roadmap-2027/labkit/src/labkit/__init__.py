"""labkit: the shared evaluation harness and data utilities for ML Roadmap 2027."""

from labkit.harness import EvalResult, run_eval
from labkit.metrics import available_metrics, get_metric, register_metric
from labkit.paths import data_dir, runs_dir
from labkit.runmeta import collect_run_metadata
from labkit.seeding import seed_everything
from labkit.splits import (
    assert_no_subject_leakage,
    group_k_fold,
    leave_one_subject_out,
    subject_train_test_split,
)

__version__ = "0.1.0"

__all__ = [
    "EvalResult",
    "assert_no_subject_leakage",
    "available_metrics",
    "collect_run_metadata",
    "data_dir",
    "get_metric",
    "group_k_fold",
    "leave_one_subject_out",
    "register_metric",
    "run_eval",
    "runs_dir",
    "seed_everything",
    "subject_train_test_split",
]
