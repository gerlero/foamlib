# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "foamlib"
copyright = "2024-2025, Gabriel S. Gerlero"
author = "Gabriel S. Gerlero"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = ["sphinx.ext.autodoc", "sphinxcontrib.mermaid"]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_logo = "../logo.png"
html_css_files = ["custom.css"]


# -- Hide private base classes ------------------------------------------------


def _hide_private_bases(app, name, obj, options, bases) -> None:
    """Show the bases of private base classes instead of the private classes."""
    i = 0
    while i < len(bases):
        base = bases[i]
        if getattr(base, "__name__", "").startswith("_"):
            bases[i : i + 1] = getattr(base, "__orig_bases__", base.__bases__)
        else:
            i += 1


def setup(app) -> None:
    app.connect("autodoc-process-bases", _hide_private_bases)
