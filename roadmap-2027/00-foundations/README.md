# Foundations

Short lessons that build the theory behind the roadmap builds. Each lesson is a marimo notebook with Altair charts, and some also have a Markdown write-up. Work through them in order.

**[Start here: what to know before the attention head](PREREQUISITES.md)**

## Math for ML recap
A targeted recap of the math ML actually uses. See [`MATH_RECAP.md`](MATH_RECAP.md) for the plan and where each piece shows up later. Each lesson starts with a skip-if-you-pass self-test: if you pass it, skip the lesson. Open them from the repo root:

| Lesson | Open with |
|---|---|
| M1. Linear algebra | `uvx --with numpy --with pandas --with altair marimo edit roadmap-2027/00-foundations/lessons/lesson_m1_linear_algebra.py` |
| M2. Multivariable calculus | `uvx --with numpy --with pandas --with altair marimo edit roadmap-2027/00-foundations/lessons/lesson_m2_calculus.py` |
| M3. Probability | `uvx --with numpy --with pandas --with altair marimo edit roadmap-2027/00-foundations/lessons/lesson_m3_probability.py` |
| M4. Optimisation | `uvx --with numpy --with pandas --with altair marimo edit roadmap-2027/00-foundations/lessons/lesson_m4_optimisation.py` |

## Lessons

| # | Lesson | Notebook |
|---|---|---|
| 0 | [Lesson 0: the Jacobian and entropy (math toolkit for lesson 1)](lessons/lesson_00_jacobian_entropy.py) | [`lesson_00_jacobian_entropy.py`](lessons/lesson_00_jacobian_entropy.py) |
| 1 | [Attention from first principles](lessons/lesson-01-attention.md) | [`lesson_01_attention.py`](lessons/lesson_01_attention.py) |

See [`STAYING_ON_TRACK.md`](STAYING_ON_TRACK.md) for how to keep the study habit going.

## Opening a notebook
From the repo root:

```bash
uvx --with numpy --with pandas --with altair marimo edit roadmap-2027/00-foundations/lessons/lesson_00_jacobian_entropy.py
uvx --with numpy --with pandas --with altair marimo edit roadmap-2027/00-foundations/lessons/lesson_01_attention.py
```

Notebooks also run as plain scripts, for example `uv run --no-project --with numpy --with pandas --with altair --with marimo python roadmap-2027/00-foundations/lessons/lesson_01_attention.py`.
