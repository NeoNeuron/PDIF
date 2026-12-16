"""Sphinx configuration for the PDIF documentation."""

import re
import sys
from datetime import date
from importlib import metadata
from pathlib import Path

# Import pdif from this checkout. The package itself does not need the
# compiled calPDIF binary to be importable, so the docs build needs neither a
# C++ toolchain nor `pip install` of the package.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# -- Project information -----------------------------------------------------

project = "PDIF"
author = "Kai Chen"
copyright = f"{date.today().year}, Kai Chen"


def _pdif_version():
    """Installed package version, else the one declared in setup.py."""
    try:
        return metadata.version("pdif")
    except metadata.PackageNotFoundError:
        setup_py = (ROOT / "setup.py").read_text()
        return re.search(r"version\s*=\s*[\"']([^\"']+)", setup_py).group(1)


release = _pdif_version()
version = release

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_design",
    "sphinx_copybutton",
    "myst_nb",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

exclude_patterns = ["_build", "**.ipynb_checkpoints", "tutorials/data"]
templates_path = ["_templates"]

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "substitution",
]
myst_heading_anchors = 3

# Tutorials are committed with their outputs. They call the compiled calPDIF
# binary, so the docs build never re-executes them; run
# `python docs/tutorials/execute.py` after changing one.
nb_execution_mode = "off"
nb_merge_streams = True

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": False,
}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_rtype = False
# Several docstrings list their methods in a "Methods:" section; render it as
# plain fields instead of method entries that clash with autodoc's own.
napoleon_custom_sections = [("Methods", "params_style")]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

suppress_warnings = ["mystnb.unknown_mime_type"]

# -- HTML output -------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = "PDIF"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"
html_show_sourcelink = False

html_theme_options = {
    "logo": {
        "text": "PDIF",
        "alt_text": "PDIF documentation home",
    },
    "github_url": "https://github.com/NeoNeuron/PDIF",
    "external_links": [
        {"name": "Project page", "url": "https://kchen513.top/pdif-site/"},
        {"name": "Paper", "url": "https://doi.org/10.34133/research.1465"},
    ],
    "header_links_before_dropdown": 6,
    "navbar_align": "left",
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "use_edit_page_button": True,
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
    "pygments_light_style": "friendly",
    "pygments_dark_style": "github-dark",
}

html_context = {
    "github_user": "NeoNeuron",
    "github_repo": "PDIF",
    "github_version": "main",
    "doc_path": "docs",
    "default_mode": "auto",
}

html_sidebars = {
    "index": [],
    "citing": [],
}
