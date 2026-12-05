# Reproduce everything with: make install && make data && make backtest
.PHONY: install data backtest test lint format

install:
	uv sync

data:
	uv run python scripts/download_data.py

backtest:
	uv run python scripts/run_backtest.py

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

format:
	uv run ruff format . && uv run ruff check --fix .
