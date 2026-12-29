from mpi4py import MPI

import numpy as np
import pytest

from p4est4py import p4est, p8est


def pytest_configure(config):
    """In parallel, stop at the first failure (-x), because the processes are then out of step."""
    if MPI.COMM_WORLD.size > 1 and not config.option.maxfail:
        config.option.maxfail = 1


@pytest.fixture(params=[p4est, p8est], ids=["p4est", "p8est"])
def pxest(request):
    """The module p4est or p8est."""
    return request.param


@pytest.fixture
def connectivity(pxest):
    """Two unit trees, side by side in x direction."""
    return pxest.Connectivity.new_brick(2, *[1] * (pxest.DIM - 1))


def touch(x, y, codimension):
    """Which quadrants touch in at least a face (1), an edge (2) or a corner (dimension).

    The quadrants are given by their corners, without the third coordinate in 2D.
    """
    overlap = np.minimum(x[:, None, -1], y[:, -1]) - np.maximum(x[:, None, 0], y[:, 0])
    return (overlap >= 0).all(axis=2) & ((overlap == 0).sum(axis=2) <= codimension)
