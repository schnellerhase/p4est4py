from mpi4py import MPI

import numpy as np
import pytest

comm = MPI.COMM_WORLD


def test_uniform(pxest, connectivity):
    forest = pxest.Forest(comm, connectivity, min_level=2)
    assert forest.is_valid()
    assert forest.mpicomm == comm
    np.testing.assert_array_equal(forest.connectivity.vertices, connectivity.vertices)
    assert forest.global_num_quadrants == 2 * 4**pxest.DIM
    counts = comm.allgather(forest.local_num_quadrants)
    np.testing.assert_array_equal(forest.global_first_quadrant, np.cumsum([0, *counts]))


def test_checksum(pxest, connectivity):
    """The checksum does not depend on the number of processes."""
    forest = pxest.Forest(comm, connectivity, min_level=2)
    alone = pxest.Forest(MPI.COMM_SELF, connectivity, min_level=2)
    assert forest.checksum() == alone.checksum()


@pytest.mark.parametrize("min_level", [-1, 16])
def test_invalid_min_level(pxest, connectivity, min_level):
    with pytest.raises(ValueError, match="min_level must be between 0 and"):
        pxest.Forest(comm, connectivity, min_level=min_level)


def test_null_communicator(pxest, connectivity):
    with pytest.raises(ValueError, match="COMM_NULL"):
        pxest.Forest(MPI.COMM_NULL, connectivity)


def test_lifetime(pxest):
    """A forest keeps its connectivity alive."""
    forest = pxest.Forest(comm, pxest.Connectivity.new_brick(*[2] * pxest.DIM))
    assert forest.connectivity.is_valid()
    assert forest.connectivity.num_trees == pxest.CHILDREN
