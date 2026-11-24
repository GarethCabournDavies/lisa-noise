# lisa-noise

[![Coverage report](https://uk-lisa-gs.github.io/lisa-noise/coverage-badge.svg)](https://uk-lisa-gs.github.io/lisa-noise/coverage.xml) [![Pipeline Status](https://github.com/uk-lisa-gs/lisa-noise/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/uk-lisa-gs/lisa-noise/actions/workflows/test.yml) [![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://uk-lisa-gs.github.io/lisa-noise/)

Python package to estimate the noise properties of the Laser Interferometer Space Antenna observatory

## Installation

Locate root directory and run the bash command

```bash
uv pip install .
```

## Documentation

The documentation is published at <https://uk-lisa-gs.github.io/lisa-noise/>.

To build it locally you need [uv](https://docs.astral.sh/uv/) and `make`. From
the root directory run

```bash
make docs
```

This installs the `docs` extra (Sphinx, Furo, MyST and sphinx-autoapi) and
writes the HTML pages to `docs/_build/html/`. Open the front page in a browser
to read them:

```bash
open docs/_build/html/index.html    # macOS; use xdg-open on Linux
```

`make docs` syncs `.venv` to the `docs` extra alone, so it uninstalls everything
else in there, including the `dev` extra and anything you added by hand such as
a Jupyter kernel. `make dev` puts the `dev` extra back. To add the documentation
tools to your existing environment and keep the rest, build with

```bash
uv run --extra docs make -C docs html
```

Warnings are treated as errors, so a broken link or cross-reference fails the
build. The API reference is regenerated from the docstrings on every build. For
a clean rebuild, delete the output first with `rm -rf docs/_build`.
