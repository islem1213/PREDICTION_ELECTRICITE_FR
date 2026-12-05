# Reproduce everything with: make install data backtest evaluate
.PHONY: install data backtest evaluate tables assets site app test lint format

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

# Static site published on Hugging Face Spaces (served locally on http://localhost:8000)
site:
	uv run python app/build_site.py
	uv run python -m http.server 8000 --directory app/site

# Interactive Gradio version, local only
app:
	cd app && uv run --extra app python app.py

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

format:
	uv run ruff format . && uv run ruff check --fix .
