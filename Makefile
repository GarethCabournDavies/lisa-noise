.PHONY: dev test lint docs

dev:
	uv sync --extra dev
	uv run pre-commit install

test:
	uv sync --extra test
	uv run pytest

lint:
	uv sync --extra dev
	uv run pre-commit run --all-files

docs:
	uv sync --extra docs
	$(MAKE) -C docs html
