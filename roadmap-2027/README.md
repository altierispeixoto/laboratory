# ML Roadmap 2027

This is an eval-first ML study plan for 2027, organised in scope-based blocks rather than calendar quarters. It lives next to the older lab folders in this repo and does not depend on them.

| Block | Deliverable | Folder | Target date | Status |
|---|---|---|---|---|
| 0 | Foundations: math recap M1–M4, lessons 0–2, micrograd, and your own small GPT trained on the RTX 2060 | [`00-foundations/`](00-foundations/) | 2027-01-31 | in progress |
| 1 | Eval-first text-to-SQL MCP agent on BIRD; QLoRA SFT of a ~0.5–1.5B model (GRPO as a stretch goal) | [`01-text2sql-agent/`](01-text2sql-agent/) | 2027-03-31 | not started |
| 2 | IMU activity recognition: Capture-24 self-supervised pretraining, UCI HAR, PAMAP2, time-series foundation models, leave-one-subject-out, plus a state space model (S4, Mamba) comparison on long windows | [`02-imu-har/`](02-imu-har/) | 2027-06-30 | not started |
| 3 | Video/VLM labels for IMU models on MMAct | [`03-vlm-labels/`](03-vlm-labels/) | 2027-09-30 | not started |
| 4 | Efficient serving and edge: vLLM AWQ serving, plus int8 on a microcontroller | [`04-edge-serving/`](04-edge-serving/) | 2027-11-15 | not started |
| 5 | Capstone: an agent over sensor event logs | [`05-capstone-sensor-agent/`](05-capstone-sensor-agent/) | 2027-12-15 | not started |

Target dates move when a block finishes early or late; the next block starts as soon as the previous one is done.

**Side track:** [RL from scratch to drive the Donkey Car](rl-donkeycar/CURRICULUM.md), from tabular RL to SAC on a VAE latent ([`rl-donkeycar/`](rl-donkeycar/)).

**On the radar** (not scheduled): temporal GNNs, KANs, and vision-language-action models.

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
  00-foundations/  lessons (Markdown + marimo notebooks), PREREQUISITES, MATH_RECAP, STAYING_ON_TRACK
  labkit/        shared eval harness, metrics registry, run metadata, subject-wise splits
  01-text2sql-agent/ 02-imu-har/ 03-vlm-labels/ 04-edge-serving/ 05-capstone-sensor-agent/
  rl-donkeycar/  side track: RL curriculum for the Donkey Car (Markdown)
  data/          gitignored; default for $LAB_DATA
  runs/ mlruns/  gitignored; eval outputs and local MLflow store
```

## Getting started
```bash
cd roadmap-2027/labkit && uv sync --locked && make test smoke
cd ../01-text2sql-agent && uv sync --locked && make test
export LAB_DATA=~/data/roadmap-2027   # optional; otherwise roadmap-2027/data/ is used
```

**Tracking:** `labkit.tracking.log_eval` logs to a local MLflow store (`roadmap-2027/mlruns/`, gitignored). To use it, run `uv sync --extra mlflow` in the build, then view the runs with `uv run mlflow ui --backend-store-uri sqlite:///../mlruns/mlflow.db`.

## Rules
- **The repo is public.** Datasets, checkpoints, adapters and MLflow stores never go in git. Adapters go to the HF Hub. Check each dataset's licence before publishing anything derived from it; for example MMAct is research-only.
- **Hardware:** RTX 2060 6 GB (Turing sm_75). It has fp16 but no bf16, and no FlashAttention-2. See the design-doc template for the details.
- **Pre-commit** runs ruff and nbstripout on `roadmap-2027/`, and blocks newly added files over 500 KB anywhere in the repo. Install it with `uvx pre-commit install`.
