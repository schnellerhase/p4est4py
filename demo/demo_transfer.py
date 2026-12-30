"""Data on a forest that follows a moving ring.

In every step the forest is coarsened where the ring was, refined where it is now, and distributed
evenly again. The data follow the quadrants. Each step writes VTK files with the levels and the
processes of the quadrants, ParaView opens ``transfer-..pvtu`` as an animation. Run it with::

    mpiexec -n 3 python -m mpi4py demo_transfer.py
"""

from mpi4py import MPI

import numpy as np

from p4est4py import p4est

comm = MPI.COMM_WORLD
min_level, max_level = 3, 7

connectivity = p4est.Connectivity.new_brick(2, 1)
forest = p4est.Forest(comm, connectivity, min_level=min_level)


def on_ring(q, center):
    """Mark the quadrants that a circle passes through or nearly does."""
    distance = np.linalg.norm(q.midpoint() - center, axis=1) - 0.25
    return np.abs(distance) < 0.5**q.level


def integral(u):
    """Integrate a function that is constant in each quadrant."""
    return comm.allreduce(np.sum(0.25**forest.quadrants.level * u))


# One value for each local quadrant
u = forest.quadrants.midpoint()[:, 0]
initial = integral(u)

for step in range(11):
    center = [0.5 + 0.1 * step, 0.5, 0]

    # A new quadrant gets the mean value of the old ones that it replaces
    first = forest.coarsen(lambda q: ~on_ring(q, center) & (q.level > min_level))
    u = np.add.reduceat(u, first[:-1]) / np.diff(first)

    # A new quadrant gets the value of the old one that contains it
    u = u[forest.refine(lambda q: on_ring(q, center) & (q.level < max_level), recursive=True)]
    u = u[forest.balance(p4est.CONNECT_FULL)]

    u = forest.partition().fixed(u)
    forest.write_vtk(f"transfer-{step:02d}")

    assert np.isclose(integral(u), initial, rtol=1e-12, atol=0)
    if comm.rank == 0:
        print(f"step {step}: quadrants per process {np.diff(forest.global_first_quadrant)}")
