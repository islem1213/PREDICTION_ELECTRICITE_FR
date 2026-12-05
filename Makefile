# Reproduce everything with: make install data backtest evaluate
.PHONY: install data backtest evaluate tables assets app test lint format

install:
	uv sync --extra app

data:
	uv run python scripts/download_data.py

backtest:
	uv run python scripts/run_backtest.py

evaluate:
	uv run python scripts/evaluate.py
	uv run python scripts/make_tables.py

tables:
	uv run python scripts/make_tables.py

assets:
	uv run python scripts/build_app_assets.py

app:
	cd app && uv run --extra app python app.py

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

format:
	uv run ruff format . && uv run ruff check --fix .
