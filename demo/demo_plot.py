"""Pictures of a forest with the numbers of its quadrants, faces, edges and nodes.

Every process draws its part of the forest: what it owns in black, the rest in pink. It writes files
like ``faces-1.png``, where 1 is the number of the process. Run it with::

    mpiexec -n 3 python -m mpi4py demo_plot.py
"""

from mpi4py import MPI

import numpy as np
import pyvista as pv

from p4est4py import p4est, p8est, plot

comm = MPI.COMM_WORLD
pv.OFF_SCREEN = True  # do not open windows


def save(plotter, name, size=800):
    """Write the picture of this process."""
    plotter.render_window.SetDPI(144)  # twice the default, for text that fits the size
    plotter.screenshot(f"{name}-{comm.rank}.png", window_size=(size, size))
    plotter.close()


def refined_forest(pxest, connectivity, point):
    """Refine a forest around a point, and create its ghost layer."""
    forest = pxest.Forest(comm, connectivity, min_level=1)
    forest.refine(lambda q: np.linalg.norm(q.midpoint() - point, axis=1) < 0.4)
    forest.balance(pxest.CONNECT_FULL)
    forest.partition()
    return forest, pxest.Ghost(forest, pxest.CONNECT_FULL)


# Quadrants with their local numbers, first those of the process, then the ghosts
point = [0.8, 0.3, 0]
forest, ghost = refined_forest(p4est, p4est.Connectivity.new_brick(2, 1), point)
save(plot.forest(forest, ghost), "quadrants")

# Faces and nodes of degree 1. Between a large quadrant and two small ones there is one face, that
# of the large one. The corner in its middle has no number.
save(plot.forest(forest, ghost, p4est.Lnodes(forest, ghost, -1)), "faces")
save(plot.forest(forest, ghost, p4est.Lnodes(forest, ghost, 1)), "nodes")

# Faces and edges of a cube
forest3, ghost3 = refined_forest(p8est, p8est.Connectivity.new_brick(1, 1, 1), [0.2, 0.2, 0.8])
save(plot.forest(forest3, ghost3, p8est.Lnodes(forest3, ghost3, -2)), "edges", size=1200)

# Data with one value for each quadrant
grid = plot.grid(forest.quadrants.corners())
grid.cell_data["distance"] = np.linalg.norm(forest.quadrants.midpoint() - point, axis=1)
plotter = pv.Plotter()
plotter.add_mesh(grid, scalars="distance", clim=[0, 1], show_edges=True)
plotter.view_xy()
save(plotter, "data")
