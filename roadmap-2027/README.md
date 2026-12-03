# ML Roadmap 2027

This is a year-long, eval-first ML study plan. It lives next to the older lab folders in this repo and does not depend on them.

| Quarter | Build | Folder | Status |
|---|---|---|---|
| Q1 | Eval-first text-to-SQL MCP agent on BIRD; QLoRA SFT of a ~0.5–1.5B model (GRPO as a stretch goal) | [`q1-text2sql/`](q1-text2sql/) | not started |
| Q2 | IMU activity recognition: Capture-24 self-supervised pretraining, UCI HAR, PAMAP2, time-series foundation models, leave-one-subject-out | [`q2-imu-har/`](q2-imu-har/) | not started |
| Q3 | Video/VLM labels for IMU models on MMAct | [`q3-vlm-labels/`](q3-vlm-labels/) | not started |
| Q4 | vLLM AWQ serving, plus int8 on a microcontroller | [`q4-edge-serving/`](q4-edge-serving/) | not started |
| Capstone | An agent over sensor event logs | [`capstone-sensor-agent/`](capstone-sensor-agent/) | not started |

Before and alongside the builds, the [`foundations/`](foundations/) lessons cover the theory, one Markdown write-up and marimo notebook per topic.

The progress log is in [`LOG.md`](LOG.md), with one dated entry per working session.

## Every build ships
1. A one-page `DESIGN.md` written from [`templates/design-doc.md`](templates/design-doc.md).
2. A pinned environment: its own `pyproject.toml` and `uv.lock`, with [`labkit`](labkit/) as an editable path dependency.
3. One-command targets: `make run`, `make eval` and `make test`.
4. CI: [`.github/workflows/roadmap.yml`](../.github/workflows/roadmap.yml) runs on CPU and only for folders that changed. It runs `uv sync --locked`, ruff, pytest and the labkit smoke eval.
5. A `MODEL_CARD.md` from [`templates/model-card.md`](templates/model-card.md), including a **Where it fails** section.

## Layout
```
roadmap-2027/
  README.md  LOG.md  templates/
  labkit/        shared eval harness, metrics registry, run metadata, subject-wise splits
  q1-text2sql/ q2-imu-har/ q3-vlm-labels/ q4-edge-serving/ capstone-sensor-agent/
  foundations/   lessons (Markdown + marimo notebooks) and STAYING_ON_TRACK.md
  data/          gitignored; default for $LAB_DATA
  runs/ mlruns/  gitignored; eval outputs and local MLflow store
```

## Getting started
```bash
cd roadmap-2027/labkit && uv sync --locked && make test smoke
cd ../q1-text2sql && uv sync --locked && make test
export LAB_DATA=~/data/roadmap-2027   # optional; otherwise roadmap-2027/data/ is used
```

**Tracking:** `labkit.tracking.log_eval` logs to a local MLflow store (`roadmap-2027/mlruns/`, gitignored). To use it, run `uv sync --extra mlflow` in the build, then view the runs with `uv run mlflow ui --backend-store-uri sqlite:///../mlruns/mlflow.db`.

## Rules
- **The repo is public.** Datasets, checkpoints, adapters and MLflow stores never go in git. Adapters go to the HF Hub. Check each dataset's licence before publishing anything derived from it; for example MMAct is research-only.
- **Hardware:** RTX 2060 6 GB (Turing sm_75). It has fp16 but no bf16, and no FlashAttention-2. See the design-doc template for the details.
- **Pre-commit** runs ruff and nbstripout on `roadmap-2027/`, and blocks newly added files over 500 KB anywhere in the repo. Install it with `uvx pre-commit install`.
