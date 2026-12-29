"""Plots with PyVista."""

import numpy as np
import numpy.typing as npt
import pyvista as pv

# VTK cell for each number of corners, and the order of its corners
_CELLS = {
    4: (pv.CellType.QUAD, [0, 1, 3, 2]),
    8: (pv.CellType.HEXAHEDRON, [0, 1, 3, 2, 4, 5, 7, 6]),
}


def grid(corners: npt.NDArray[np.float64]) -> pv.UnstructuredGrid:
    """Create a grid with one cell for each quadrant, in the same order.

    Args:
        corners: Corners of each quadrant, as returned by ``Quadrants.corners``.

    Returns:
        The grid. Its cells share no points.
    """
    n, size, _ = corners.shape
    cell_type, order = _CELLS[size]
    cells = np.arange(n * size).reshape(n, size)[:, order]
    return pv.UnstructuredGrid({cell_type: cells}, corners.reshape(-1, 3))
