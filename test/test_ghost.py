import sys

from mpi4py import MPI

import numpy as np
import pytest
from conftest import touch

comm = MPI.COMM_WORLD


def global_index(forest, ghost):
    """Global index of each ghost."""
    owner = np.repeat(np.arange(comm.size), np.diff(ghost.proc_offsets))
    return forest.global_first_quadrant[owner] + ghost.ghosts.local_num


@pytest.mark.parametrize("name", ["CONNECT_FACE", "CONNECT_ALMOST", "CONNECT_FULL"])
def test_ghosts(pxest, forest, name):
    """Search the neighbors among the quadrants of all processes."""
    ghost = pxest.Ghost(forest, getattr(pxest, name))
    assert ghost.btype == getattr(pxest, name)
    index = global_index(forest, ghost)
    x = np.concatenate(comm.allgather(forest.quadrants.corners()))
    np.testing.assert_array_equal(ghost.ghosts.corners(), x[index])

    dim = pxest.DIM
    x = x[..., :dim]
    own = slice(*forest.global_first_quadrant[comm.rank :][:2])
    codimension = {"CONNECT_FACE": 1, "CONNECT_ALMOST": dim - 1, "CONNECT_FULL": dim}[name]
    neighbors = touch(x[own], x, codimension).any(axis=0)
    neighbors[own] = False
    np.testing.assert_array_equal(index, np.flatnonzero(neighbors))


@pytest.mark.parametrize("dtype", [np.bool_, np.int64, np.float32, np.complex128])
def test_exchange_data(pxest, forest, dtype):
    """Exchange data that depend on the global index."""

    def data(index):
        return (index[:, None] % [7, 2]).astype(dtype)

    ghost = pxest.Ghost(forest, pxest.CONNECT_FULL)
    own = np.arange(*forest.global_first_quadrant[comm.rank :][:2])
    result = ghost.exchange_data(data(own))
    assert result.dtype == dtype
    np.testing.assert_array_equal(result, data(global_index(forest, ghost)))


def test_wrong_rows(pxest, forest):
    ghost = pxest.Ghost(forest, pxest.CONNECT_FULL)
    with pytest.raises(ValueError, match="one row for each quadrant"):
        ghost.exchange_data(np.zeros(forest.local_num_quadrants + 1))
    # A copy would be sent instead of these
    with pytest.raises(TypeError, match="incompatible function arguments"):
        ghost.exchange_data(np.zeros((2, 2), order="F"))
    with pytest.raises(TypeError, match="incompatible function arguments"):
        ghost.exchange_data(np.zeros((2, 2))[:, 0])


def test_changed_forest(pxest, forest):
    ghost = pxest.Ghost(forest, pxest.CONNECT_FULL)
    forest.refine(np.ones(forest.local_num_quadrants, bool))
    with pytest.raises(RuntimeError, match="forest has changed"):
        ghost.exchange_data(np.zeros(forest.local_num_quadrants))


def test_lifetime(pxest, forest):
    """A ghost layer keeps its forest alive, and its array keeps the ghost layer alive."""
    references = sys.getrefcount(forest)
    ghost = pxest.Ghost(forest, pxest.CONNECT_FULL)
    assert sys.getrefcount(forest) == references + 1
    references = sys.getrefcount(ghost)
    offsets = ghost.proc_offsets
    assert not offsets.flags.writeable
    assert not offsets.flags.owndata
    assert sys.getrefcount(ghost) == references + 1
