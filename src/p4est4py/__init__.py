"""Parallel adaptive quadtrees and octrees, based on p4est.

The module :mod:`p4est4py.p4est` is for forests of quadtrees in 2D, :mod:`p4est4py.p8est` for
forests of octrees in 3D. Both have the same contents, with the names of the C library without
its prefix, so code for both dimensions can use one of them under a common name, as with
``p4est_to_p8est.h``::

    from p4est4py import p8est as p4est

Plots are in :mod:`p4est4py.plot`, which needs PyVista.
"""

from importlib.metadata import version

__version__: str = version("p4est4py")
