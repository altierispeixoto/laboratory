.PHONY: sync test smoke lint fmt

sync:
	uv sync --locked

test:
	uv run --locked pytest

smoke:
	uv run --locked labkit-smoke

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .

fmt:
	uv run --locked ruff format .
	uv run --locked ruff check --fix .
