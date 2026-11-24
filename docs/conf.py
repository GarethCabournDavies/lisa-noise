project = "lisa-noise"
copyright = "2026, the lisa-noise developers"
author = "Charlie Hoy, Ollie Burke, Joe Bayley"
release = "0.0.1"

extensions = ["myst_parser", "sphinx.ext.napoleon", "autoapi.extension"]
myst_enable_extensions = ["dollarmath"]
html_theme = "furo"

# Working notes kept next to the docs, not part of them.
exclude_patterns = ["_build", "modelled_release_plan.md", "pipeline_review.md"]

# API reference, generated from the source without importing the package.
autoapi_dirs = ["../lisa_noise"]
autoapi_options = ["members", "undoc-members", "show-module-summary"]
autoapi_own_page_level = "module"
