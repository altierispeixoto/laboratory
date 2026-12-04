# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment Setup

This project uses `uv` for Python package management (Python 3.12+):

```bash
uv venv && source .venv/bin/activate && uv sync
```

For Jupyter work:
```bash
jupyter notebook  # or jupyter lab
```

## Repository Structure

This is an educational ML/data science lab with four main areas:

- **`foundations/`** — Core ML algorithms (classification, clustering, regression, dimensionality reduction, etc.)
- **`advanced/`** — Complex techniques (neural networks from scratch, graph NNs, genetic algorithms, PySpark, AutoML)
- **`business-cases/`** — Real-world applications (stock analysis, churn prediction, NLP, RL, etc.)
- **`courses/pytorch-professional/`** — Structured PyTorch course across 4 modules:
  - Module 1: Foundations
  - Module 2: Advanced Architectures (custom, vision, NLP)
  - Module 3: Optimization
  - Module 4: Preparing Models for Deployment (MLflow, ONNX, quantization, pruning)
- **`roadmap-2027/`** — ML Roadmap 2027, organised as scope-based blocks with movable target dates (see `roadmap-2027/README.md`). `00-foundations` holds lessons as marimo notebooks and is a uv project too (open lessons with `just lesson <name>`; its tests run every notebook as a script). Unlike the legacy folders, each build (`01-text2sql-agent`, `02-imu-har`, `03-vlm-labels`, `04-edge-serving`, `05-capstone-sensor-agent`) is its own uv project with its own `uv.lock` and depends on the shared `roadmap-2027/labkit` package (eval harness, metrics, run metadata, subject-wise splits) as an editable path dependency. Work inside the build folder: `uv sync --locked`, `make test`, `make eval`. Data lives under `$LAB_DATA` and never in git (public repo). Hardware is an RTX 2060 (sm_75): fp16 only, no bf16, no FlashAttention-2.

## Tech Stack

- **Deep Learning:** PyTorch + PyTorch Lightning, TensorFlow
- **ML:** Scikit-learn, PyCaret, fastai
- **NLP/Vision:** HuggingFace Transformers, diffusers, torchvision, OpenCV
- **Graph ML:** torch-geometric
- **MLOps:** MLflow, ONNX + onnxruntime, onnx-tf
- **Data:** Pandas, NumPy, PyArrow
- **Distributed:** PySpark
- **Optimization:** Optuna

## Working with Notebooks

Most work happens in `.ipynb` files. Use `NotebookEdit` tool to modify cells. Each subdirectory typically contains one or more notebooks alongside data files or supporting Python modules.

The `courses/pytorch-professional/` assignments follow a consistent pattern: lecture notebooks for reference and an `assignment/` subdirectory with the actual work (`C{course}M{module}_Assignment.ipynb`).
