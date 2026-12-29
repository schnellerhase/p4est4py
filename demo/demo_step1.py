"""Small quadrants around a circle and small octants around a sphere, similar to p4est_step1.c.

The forest is refined level by level and distributed evenly after each step. Run it with::

    mpiexec -n 3 python -m mpi4py demo_step1.py
"""

from mpi4py import MPI

import numpy as np

from p4est4py import p4est, p8est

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
    if comm.rank == 0:
        print(f"{pxest.DIM}D: quadrants per process {np.diff(forest.global_first_quadrant)}")
