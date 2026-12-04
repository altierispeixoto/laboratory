# One-command entry points for 00-foundations. Open lessons with `just lesson <name>` from the repo root.
.PHONY: sync run eval test lint

sync:
	uv sync --locked

run:
	uv run --locked marimo edit --watch lessons

eval:
	@echo "00-foundations: lessons have no eval; 'make test' runs every notebook as a script" >&2; exit 1

test:
	uv run --locked pytest

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
