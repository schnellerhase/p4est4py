from mpi4py import MPI

import numpy as np
import pytest

comm = MPI.COMM_WORLD


@pytest.fixture
def quadrants(pxest, connectivity):
    return pxest.Forest(MPI.COMM_SELF, connectivity, min_level=1).quadrants


def coordinates(quadrants):
    return np.stack([getattr(quadrants, x) for x in "xyz" if hasattr(quadrants, x)], axis=-1)


def unit_corners(pxest):
    """Corners of the unit square or cube in z-order."""
    return np.arange(pxest.CHILDREN)[:, None] >> np.arange(pxest.DIM) & 1


def test_members(pxest, quadrants):
    assert len(quadrants) == 2 * pxest.CHILDREN
    x = np.tile(unit_corners(pxest), (2, 1)) * pxest.ROOT_LEN // 2
    np.testing.assert_array_equal(coordinates(quadrants), x)
    np.testing.assert_array_equal(quadrants.level, [1] * len(quadrants))
    np.testing.assert_array_equal(quadrants.which_tree, np.repeat([0, 1], pxest.CHILDREN))
    np.testing.assert_array_equal(quadrants.local_num, range(len(quadrants)))


@pytest.mark.parametrize("name", ["x", "y", "level", "which_tree", "local_num"])
def test_type(quadrants, name):
    assert getattr(quadrants, name).dtype == np.int32


def test_partition(pxest, connectivity, quadrants):
    """The quadrants of all processes together are those of a single process."""
    q = pxest.Forest(comm, connectivity, min_level=1).quadrants
    np.testing.assert_array_equal(q.local_num, range(len(q)))
    for name in ("x", "y", "level", "which_tree"):
        together = np.concatenate(comm.allgather(getattr(q, name)))
        np.testing.assert_array_equal(together, getattr(quadrants, name))


def test_parent(pxest, connectivity):
    forest = pxest.Forest(MPI.COMM_SELF, connectivity)
    roots = forest.quadrants
    np.testing.assert_array_equal(roots.parent().level, roots.level)
    forest.refine(roots.which_tree == 0)
    index = forest.refine(forest.quadrants.x == 0)
    parents = forest.quadrants.parent()
    np.testing.assert_array_equal(parents.local_num, range(len(parents)))
    children = index == 0
    assert np.count_nonzero(children) == pxest.CHILDREN
    np.testing.assert_array_equal(parents.level[children], 1)
    np.testing.assert_array_equal(coordinates(parents)[children], 0)


def test_corners(pxest, quadrants):
    x = coordinates(quadrants) / pxest.ROOT_LEN
    x[:, 0] += quadrants.which_tree
    corners = quadrants.corners()
    assert corners.shape == (len(quadrants), pxest.CHILDREN, 3)
    expected = x[:, None] + unit_corners(pxest) / 2
    np.testing.assert_array_equal(corners[..., : pxest.DIM], expected)
    np.testing.assert_array_equal(quadrants.midpoint(), corners.mean(axis=1))
