# Installation

`lisa-noise` needs Python 3.12 or later and is installed with
[uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Install

From the repository root:

```bash
uv pip install .
```

## Development install

```bash
make dev
```

This runs `uv sync --extra dev` (an editable install with `pytest` and
`pre-commit`) and installs the pre-commit hooks. See [](contributing.md).

## Extras

| Extra | Adds | For |
|-------|------|-----|
| `dev` | `pytest`, `pytest-cov`, `pre-commit` | development and tests |
| `docs` | `sphinx`, `furo`, `myst-parser`, `sphinx-autoapi` | building these pages |

Extras combine with commas, e.g. `uv pip install -e ".[dev,docs]"`.
