from mpi4py import MPI

import numpy as np
import pytest

pytest.importorskip("pyvista")
from p4est4py import plot


def test_grid(pxest, connectivity):
    forest = pxest.Forest(MPI.COMM_WORLD, connectivity, min_level=1)
    forest.refine(lambda q: q.midpoint()[:, 0] < 1)
    quadrants = forest.quadrants
    grid = plot.grid(quadrants.corners())
    size = grid.compute_cell_sizes()["Area" if pxest.DIM == 2 else "Volume"]
    np.testing.assert_allclose(grid.cell_centers().points, quadrants.midpoint())
    np.testing.assert_allclose(size, 0.5 ** (pxest.DIM * quadrants.level))
