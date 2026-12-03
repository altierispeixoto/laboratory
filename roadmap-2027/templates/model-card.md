# Model card: <model name>

| | |
|---|---|
| **Build** | `<folder>` (Q?) |
| **Version / date** | v0.1, YYYY-MM-DD |
| **Base model** | ... (licence) |
| **Weights / adapter** | HF Hub link (never in git) |
| **Git SHA of the eval run** | from `summary.json` → `metadata.git_sha` |
| **Licence** | ... (must respect the base model and data licences) |

## Intended use
What it is for and who uses it. **Out of scope:** what it must not be used for.

## Training data
Datasets, versions, licences, preprocessing and the split rule (for example leave-one-subject-out).

## Training procedure
Method (SFT, QLoRA, GRPO, self-supervised pretraining ...), key hyperparameters, seed(s), and GPU and wall-clock time.

### Hardware notes (Turing sm_75, RTX 2060 6 GB)
- Trained and evaluated in **fp16**. Turing has no bf16, so check for overflow/NaN and use loss scaling.
- Attention ran with **SDPA**, because FlashAttention-2 needs sm_80+.
- Quantised inference: which kernel path actually ran (for example AWQ GEMM rather than Marlin, which needs sm_80+).
- Peak VRAM: ... GB.

## Evaluation
| Split | Metric | Score | Baseline | Notes |
|---|---|---|---|---|
| ... | ... | ... | ... | ... |

Produced by `make eval`. The raw results are in `predictions.jsonl` and `summary.json`; give the MLflow run id here.

### Slices
Report per-slice scores (subject, difficulty, activity, device ...) from `summary.json → slices`.

## Where it fails
> This section is required. List concrete failure modes with examples, not general caveats.

| Failure mode | Example (id / input) | How often | Suspected cause | Mitigation / next step |
|---|---|---|---|---|
| ... | ... | ... | ... | ... |

- The worst slices and why.
- Inputs outside the training distribution (new subjects, devices, schemas, sampling rates).
- Errors and timeouts recorded by the harness (`error` field).

## Ethical and privacy considerations
Data subjects, consent and licence terms, sensitive attributes, and the misuse risk.

## How to reproduce
```bash
cd roadmap-2027/<folder>
uv sync --locked
LAB_DATA=~/data/roadmap-2027 make eval
```
