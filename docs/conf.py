"""Sphinx configuration for the reticore manual (also the shared theme for downstream tools)."""

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

from reticore import __version__  # noqa: E402

project = "reticore"
author = "Zakir Ullah"
copyright = "2026, Zakir Ullah"
version = release = __version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
]
myst_enable_extensions = ["dollarmath", "colon_fence", "deflist"]
autosummary_generate = True
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": True}
autodoc_typehints = "description"
napoleon_numpy_docstring = True
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build", "manual-template"]
# contents.md holds the toctree, so index.md can stay plain Markdown that
# also reads well on GitHub.
root_doc = "contents"

html_theme = "furo" if __import__("importlib").util.find_spec("furo") else "alabaster"
html_title = f"reticore {version}"
