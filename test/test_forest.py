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


def test_refine(pxest, connectivity):
    forest = pxest.Forest(comm, connectivity, min_level=1)
    old = forest.quadrants
    flags = old.x == 0
    index = forest.refine(flags)
    expected = np.repeat(np.arange(len(old)), np.where(flags, pxest.CHILDREN, 1))
    np.testing.assert_array_equal(index, expected)
    np.testing.assert_array_equal(forest.quadrants.level, 1 + flags[index])
    assert forest.is_valid()


def test_recursive_refine(pxest, connectivity):
    """The function is called again with all quadrants, until it marks none."""

    def flags(q):
        return (q.x == 0) & (q.level < 4)

    forest, other = (pxest.Forest(comm, connectivity, min_level=1) for _ in range(2))
    index = forest.refine(flags, recursive=True)
    expected = np.arange(other.local_num_quadrants)
    for _ in range(3):
        expected = expected[other.refine(flags(other.quadrants))]
    np.testing.assert_array_equal(index, expected)
    assert forest.checksum() == other.checksum()
    assert not flags(forest.quadrants).any()


def test_wrong_flags(pxest, connectivity):
    forest = pxest.Forest(comm, connectivity)
    n = forest.local_num_quadrants
    with pytest.raises(ValueError, match="one flag for each quadrant"):
        forest.refine(np.ones(n + 1, bool))
    with pytest.raises(TypeError, match="incompatible function arguments"):
        forest.refine(np.ones(n, int))
    with pytest.raises(TypeError, match="must return an array of bool"):
        forest.refine(lambda q: q.level)
    with pytest.raises(TypeError, match="incompatible function arguments"):
        forest.refine(np.ones(n, bool), recursive=True)
    assert forest.global_num_quadrants == 2
