# Foundations

Short lessons that build the theory behind the roadmap builds. Each lesson is a marimo notebook with Altair charts, and some also have a Markdown write-up. Work through them in order.

**[Start here: what to know before the attention head](PREREQUISITES.md)**

## Math for ML recap
A targeted recap of the math ML actually uses. See [`MATH_RECAP.md`](MATH_RECAP.md) for the plan and where each piece shows up later. Each lesson starts with a skip-if-you-pass self-test: if you pass it, skip the lesson. Open each one with the command in the table (see [Opening a notebook](#opening-a-notebook)):

| Lesson | Open with |
|---|---|
| M1. Linear algebra | `just lesson lesson_m1_linear_algebra` |
| M2. Multivariable calculus | `just lesson lesson_m2_calculus` |
| M3. Probability | `just lesson lesson_m3_probability` |
| M4. Optimisation | `just lesson lesson_m4_optimisation` |

## Lessons

| # | Lesson | Notebook |
|---|---|---|
| 0 | [Lesson 0: the Jacobian and entropy (math toolkit for lesson 1)](lessons/lesson_00_jacobian_entropy.py) | [`lesson_00_jacobian_entropy.py`](lessons/lesson_00_jacobian_entropy.py) |
| 1 | [Attention from first principles](lessons/lesson-01-attention.md) | [`lesson_01_attention.py`](lessons/lesson_01_attention.py) |

See [`STAYING_ON_TRACK.md`](STAYING_ON_TRACK.md) for how to keep the study habit going.

## Opening a notebook
The repo-root [`justfile`](../../justfile) opens notebooks in marimo with `--watch`, so edits saved in another editor reload in the browser. Run it from anywhere in the repo:

| Command | What it does |
|---|---|
| `just` | List the recipes |
| `just lesson <name>` | Open one lesson, e.g. `just lesson lesson_01_attention` (the `.py` is optional). An unknown name prints the available lessons. |
| `just lessons` | Open the whole `lessons/` folder and pick a notebook from marimo's file browser |
| `just nb <path>` | Open any marimo notebook in the repo; the path is relative to where you run it |

Without `just`, run the same command directly from the repo root:

```bash
uvx --with numpy --with pandas --with altair marimo edit --watch roadmap-2027/00-foundations/lessons/lesson_01_attention.py
```

Notebooks also run as plain scripts, for example `uv run --no-project --with numpy --with pandas --with altair --with marimo python roadmap-2027/00-foundations/lessons/lesson_01_attention.py`.
