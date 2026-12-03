# Design doc: <build name>

> One page. Write it before the first training run and update it when a decision changes.

| | |
|---|---|
| **Owner** | Alt |
| **Block / build** | Block ? / `<folder>` |
| **Status** | draft / in progress / done |
| **Last updated** | YYYY-MM-DD |

## 1. Problem and why it matters
State the question this build answers in two or three sentences, and who would use the result.

## 2. Success criteria (eval first)
- **Primary metric:** ..., measured on ... (split, size), using `labkit.run_eval`
- **Baseline to beat:** ... (score, source)
- **Target:** ...
- **Slices to report:** ... (for example difficulty, subject, device position)

## 3. Data
| Dataset | Licence | Size | Where (`$LAB_DATA/...`) | Split rule |
|---|---|---|---|---|
| ... | ... | ... | ... | subject-wise / official |

Data, weights and adapters **never** go in git (the repo is public). Adapters go to the HF Hub.

## 4. Approach
The model, training method and key hyperparameters, plus what you will try first and second.

## 5. Compute budget and hardware constraints
- **Local:** RTX 2060 6 GB, Turing **sm_75**, 62 GB RAM, about 100 GB of free disk.
  - **fp16 only, no bf16:** set `torch_dtype=torch.float16`, `bnb_4bit_compute_dtype=torch.float16` and `fp16=True`, never `bf16=True`.
  - **No FlashAttention-2** (it needs sm_80+). Use `attn_implementation="sdpa"`.
  - **6 GB VRAM:** QLoRA 4-bit, gradient checkpointing, small micro-batches with gradient accumulation, and short max sequence lengths.
  - **Quantised kernels:** AWQ Marlin and FP8 kernels need sm_80+, so check what runs on sm_75 before relying on it.
- **Cloud (if any):** ... GPU-hours, provider, cost cap.

## 6. Risks and open questions
- ...

## 7. Deliverables
- [ ] Pinned env (`uv.lock`) and one-command run (`make run`, `make eval`)
- [ ] CI green
- [ ] `MODEL_CARD.md` with a **Where it fails** section
- [ ] Entry in `../LOG.md`
