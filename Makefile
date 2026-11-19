.PHONY: dev test lint docs

dev:
	uv sync --extra dev
	uv run pre-commit install

test:
	uv sync --extra dev
	uv run pytest --cov=lisa_noise --cov-report=xml --cov-report=term:skip-covered

lint:
	uv sync --extra dev
	uv run pre-commit run --all-files

docs:
	uv sync --extra docs
	$(MAKE) -C docs html SPHINXBUILD="uv run sphinx-build"
