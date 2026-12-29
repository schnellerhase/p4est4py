from mpi4py import MPI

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
