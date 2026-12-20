.PHONY: install lint typecheck test check paper report tables numbers

install:
	uv sync --extra 3d
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest -q --cov

check: lint typecheck test

# needs tectonic (brew install tectonic); tables come from results/, never typed by hand
paper:
	uv run python scripts/paper_assets.py
	cd paper && tectonic -X compile main.tex

report:
	uv run python scripts/paper_assets.py
	cd paper && tectonic -X compile report.tex

# every generated table and number, from results/ alone (CI checks they match)
tables:
	uv run python scripts/paper_assets.py

# numbers in the README, project page and paper that the report does not contain
numbers:
	uv run python scripts/check_numbers.py
