"""Small quadrants around a circle and small octants around a sphere, similar to p4est_step1.c.

The forest is refined level by level and distributed evenly after each step. The pictures
``step1-2d.png`` and ``step1-3d.png`` show which process has which quadrants. As in the C program,
the forest is also written to VTK files, ParaView opens ``step1-2d.pvtu`` and ``step1-3d.pvtu``.
Run it with::

    mpiexec -n 3 python -m mpi4py demo_step1.py
"""

from mpi4py import MPI

import numpy as np

from p4est4py import p4est, p8est, plot

comm = MPI.COMM_WORLD

for pxest in p4est, p8est:
    center = [0.5, 0.5, 0.5 * (pxest.DIM - 2)]
    forest = pxest.Forest(comm, pxest.Connectivity.new_brick(*[1] * pxest.DIM))
    for _ in range(5):
        q = forest.quadrants
        distance = np.abs(np.linalg.norm(q.midpoint() - center, axis=1) - 0.3)
        forest.refine(distance < 0.5**q.level)
        forest.partition()

    volume = comm.allreduce(np.sum(0.5 ** (pxest.DIM * forest.quadrants.level)))
    assert volume == 1

    forest.write_vtk(f"step1-{pxest.DIM}d")
    corners = comm.gather(forest.quadrants.corners())
    if comm.rank == 0:
        print(f"{pxest.DIM}D: quadrants per process {np.diff(forest.global_first_quadrant)}")
        grid = plot.grid(np.concatenate(corners))
        grid.cell_data["process"] = np.repeat(np.arange(comm.size), [len(c) for c in corners])
        if pxest.DIM == 3:
            # Leave out the half in front to show the inside
            grid = grid.extract_cells(grid.cell_centers().points[:, 1] > 0.5)
        grid.plot(
            scalars="process",
            cmap="Set2",
            show_edges=True,
            show_scalar_bar=False,
            cpos="xy" if pxest.DIM == 2 else (1, -3, 1),
            window_size=(600, 600),
            off_screen=True,
            screenshot=f"step1-{pxest.DIM}d.png",
        )
