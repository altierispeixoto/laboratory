# One-command entry points for q2-imu-har. Replace the placeholders as the build grows.
.PHONY: sync run eval test lint

sync:
	uv sync --locked

run:
	@echo "q2-imu-har: 'make run' is not implemented yet; see DESIGN.md" >&2; exit 1

eval:
	@echo "q2-imu-har: 'make eval' is not implemented yet; see DESIGN.md" >&2; exit 1

test:
	uv run --locked pytest

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
