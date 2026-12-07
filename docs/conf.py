"""Sphinx configuration for the manim-torch documentation."""

import manim_torch

project = "manim-torch"
author = "Mohammed Fahd"
copyright = "2026, Mohammed Fahd"
release = manim_torch.__version__
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build"]

html_theme = "furo"
html_title = f"manim-torch {release}"

html_static_path = ["_static"]
html_favicon = "_static/favicon.png"
html_theme_options = {
    "light_logo": "logo-light.png",
    "dark_logo": "logo-dark.png",
    # The logo already says "manim-torch".
    "sidebar_hide_name": True,
}
