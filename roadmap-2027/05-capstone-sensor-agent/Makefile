# One-command entry points for 05-capstone-sensor-agent. Replace the placeholders as the build grows.
.PHONY: sync run eval test lint

sync:
	uv sync --locked

run:
	@echo "05-capstone-sensor-agent: 'make run' is not implemented yet; see DESIGN.md" >&2; exit 1

eval:
	@echo "05-capstone-sensor-agent: 'make eval' is not implemented yet; see DESIGN.md" >&2; exit 1

test:
	uv run --locked pytest

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
