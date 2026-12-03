# Foundations

Short lessons that build the theory behind the roadmap builds. Each lesson is a Markdown write-up plus a marimo notebook with Altair charts. Work through them in order.

| # | Lesson | Notebook |
|---|---|---|
| 1 | [Attention from first principles](lessons/lesson-01-attention.md) | [`lesson_01_attention.py`](lessons/lesson_01_attention.py) |

See [`STAYING_ON_TRACK.md`](STAYING_ON_TRACK.md) for how to keep the study habit going.

## Opening a notebook
From the repo root:

```bash
uvx --with numpy --with pandas --with altair marimo edit roadmap-2027/foundations/lessons/lesson_01_attention.py
```

Notebooks also run as plain scripts, for example `uv run --no-project --with numpy --with pandas --with altair --with marimo python roadmap-2027/foundations/lessons/lesson_01_attention.py`.
