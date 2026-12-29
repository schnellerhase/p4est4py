"""Configuration of Sphinx."""

import functools
import subprocess
import sys
import typing
from importlib.metadata import version as installed_version
from pathlib import Path


class Annotated:
    """Drops the shapes of arrays from the type stubs, because Sphinx cannot show them."""

    def __class_getitem__(cls, item):
        return item[0]


register_overload = typing.overload


@functools.wraps(register_overload)
def overload(function):
    """Keep the last overload with the docstrings of all, because Sphinx looks only at that one."""
    register_overload(function)
    # The docstring of the previous overload already has those of the ones before
    docstrings = [f.__doc__ for f in typing.get_overloads(function)[-2:]]
    function.__doc__ = "\n\n".join(filter(None, docstrings))
    return function


typing.Annotated = Annotated
typing.overload = overload

project = "p4est4py"
author = "The p4est4py developers"
release = installed_version("p4est4py")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
]
exclude_patterns = ["_build"]
nitpicky = True
# Types of NumPy and PyVista have other names in their documentation
nitpick_ignore_regex = [("py:class", r"(numpy|pyvista)\..*")]

autodoc_default_options = {"members": True, "member-order": "bysource"}
autodoc_class_signature = "separated"
autodoc_typehints_format = "short"

intersphinx_mapping = {
    "mpi4py": ("https://mpi4py.readthedocs.io/en/stable", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "python": ("https://docs.python.org/3", None),
    "pyvista": ("https://docs.pyvista.org", None),
}

myst_enable_extensions = ["attrs_inline"]

html_theme = "pydata_sphinx_theme"
html_theme_options = {"github_url": "https://github.com/schnellerhase/p4est4py"}
# Pages without subpages, their navigation on the left would be empty
html_sidebars = {"design": [], "installation": []}


def draw_pictures(app) -> None:
    """Run the demos, some of them write the pictures of their pages."""
    source = Path(app.srcdir)
    output = source / "_generated"
    output.mkdir(exist_ok=True)
    for demo in (source.parent / "demo").glob("demo_*.py"):
        subprocess.run(
            ["mpiexec", "-n", "2", sys.executable, "-m", "mpi4py", demo], cwd=output, check=True
        )


def setup(app) -> None:
    """Draw the pictures before Sphinx looks for them."""
    app.connect("builder-inited", draw_pictures)
