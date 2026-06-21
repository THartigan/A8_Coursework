"""Sphinx configuration for the TPU 2026 project documentation."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
DOCS_SOURCE = Path(__file__).resolve().parent

sys.path.insert(0, str(SCRIPTS))

# ``rewards`` depends on two scalar configuration values but importing the real
# config intentionally validates TPU topology. Supply only those documented
# values so a CPU-only docs build never executes accelerator setup.
config_stub = types.ModuleType("config")
config_stub.REWARD_PROFILE = "improvement-2"
config_stub.TOTAL_GENERATION_STEPS = 768
sys.modules.setdefault("config", config_stub)

mpl_cache = DOCS_SOURCE.parent / "_build" / "_mpl_cache"
mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))

project = "GRPO Fine-Tuning Gemma 3"
copyright = "2026, Thomas Hartigan"
author = "Thomas Hartigan"
release = "1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "autoapi.extension",
    "sphinx_copybutton",
    "sphinx_design",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = False
napoleon_numpy_docstring = True

# AutoAPI parses source rather than importing it, so the complete API can be
# documented on machines without the TPU/JAX training environment.
autoapi_type = "python"
autoapi_dirs = [str(ROOT / "scripts"), str(ROOT / "tools")]
autoapi_root = "autoapi"
autoapi_add_toctree_entry = False
autoapi_keep_files = True
autoapi_options = [
    "members",
    "undoc-members",
    "private-members",
    "show-inheritance",
    "show-module-summary",
    "special-members",
]

# The documentation environment deliberately excludes the TPU/JAX training
# stack. Mocking these imports lets autodoc describe modules without silently
# turning the docs environment into a second training environment.
autodoc_mock_imports = [
    "datasets", "grain", "jax", "kagglehub", "qwix", "tensorflow_datasets",
    "transformers", "tunix", "wandb",
]

html_theme = "furo"
html_title = "GRPO Fine-Tuning Gemma 3"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
    "top_of_page_button": "edit",
    "source_repository": "https://github.com/THartigan/tpu-2026/",
    "source_branch": "main",
    "source_directory": "docs/source/",
}
