import sys

import numpy as np
import pytest

from p4est4py import p4est, p8est


def test_single_tree(pxest):
    connectivity = pxest.Connectivity.new_brick(*[1] * pxest.DIM)
    assert connectivity.is_valid()
    assert connectivity.num_trees == 1
    assert connectivity.vertices.shape == (pxest.CHILDREN, 3)
    np.testing.assert_array_equal(connectivity.tree_to_vertex, [range(pxest.CHILDREN)])
    np.testing.assert_array_equal(connectivity.tree_to_tree, [[0] * pxest.FACES])
    np.testing.assert_array_equal(connectivity.tree_to_face, [range(pxest.FACES)])


def test_neighbors_2d():
    connectivity = p4est.Connectivity.new_brick(2, 1)
    np.testing.assert_array_equal(connectivity.tree_to_tree, [[0, 1, 0, 0], [0, 1, 1, 1]])
    np.testing.assert_array_equal(connectivity.tree_to_face, [[0, 0, 2, 3], [1, 1, 2, 3]])


def test_neighbors_3d():
    connectivity = p8est.Connectivity.new_brick(1, 1, 2)
    np.testing.assert_array_equal(
        connectivity.tree_to_tree, [[0, 0, 0, 0, 0, 1], [1, 1, 1, 1, 0, 1]]
    )
    np.testing.assert_array_equal(
        connectivity.tree_to_face, [[0, 1, 2, 3, 4, 4], [0, 1, 2, 3, 5, 5]]
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_periodic(pxest, axis):
    """A single tree is its own neighbor, but across the opposite face."""
    if axis >= pxest.DIM:
        pytest.skip("only in 3D")
    periodic = {f"periodic_{'abc'[axis]}": True}
    connectivity = pxest.Connectivity.new_brick(*[1] * pxest.DIM, **periodic)
    faces = list(range(pxest.FACES))
    faces[2 * axis : 2 * axis + 2] = [2 * axis + 1, 2 * axis]
    np.testing.assert_array_equal(connectivity.tree_to_face, [faces])


def test_from_arrays(pxest, connectivity):
    """The same trees in another order, with an array that is not contiguous."""
    other = pxest.Connectivity(connectivity.vertices, connectivity.tree_to_vertex[::-1])
    assert other.is_valid()
    np.testing.assert_array_equal(other.vertices, connectivity.vertices)
    np.testing.assert_array_equal(other.tree_to_vertex, connectivity.tree_to_vertex[::-1])
    np.testing.assert_array_equal(other.tree_to_tree, 1 - connectivity.tree_to_tree[::-1])
    np.testing.assert_array_equal(other.tree_to_face, connectivity.tree_to_face[::-1])


def test_rotated_trees():
    """The second tree is rotated by 90 degrees, its face 2 is on face 1 of the first one."""
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0]], float)
    trees = np.array([[0, 1, 2, 3], [3, 1, 5, 4]], np.int32)
    connectivity = p4est.Connectivity(vertices, trees)
    np.testing.assert_array_equal(connectivity.tree_to_tree, [[0, 1, 0, 0], [1, 1, 0, 1]])
    np.testing.assert_array_equal(connectivity.tree_to_face, [[0, 2 + 4, 2, 3], [0, 1, 1 + 4, 3]])


def test_wrong_arrays(pxest):
    vertices = np.zeros((pxest.CHILDREN, 3))
    trees = np.arange(pxest.CHILDREN, dtype=np.int32)[None]
    with pytest.raises(ValueError, match="does not exist"):
        pxest.Connectivity(vertices, trees + 1)
    with pytest.raises(ValueError, match="does not exist"):
        pxest.Connectivity(vertices, trees - 1)
    with pytest.raises(ValueError, match="positive"):
        pxest.Connectivity(vertices, trees[:0])
    with pytest.raises(TypeError, match="incompatible function arguments"):
        pxest.Connectivity(vertices[:, :2], trees)
    with pytest.raises(TypeError, match="incompatible function arguments"):
        pxest.Connectivity(vertices, trees.astype(np.int64))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_no_trees(pxest, axis):
    if axis >= pxest.DIM:
        pytest.skip("only in 3D")
    n = [1] * pxest.DIM
    n[axis] = 0
    with pytest.raises(ValueError, match="positive"):
        pxest.Connectivity.new_brick(*n)


@pytest.mark.parametrize("name", ["vertices", "tree_to_vertex", "tree_to_tree", "tree_to_face"])
def test_views(pxest, name):
    """The arrays are read-only and keep the connectivity alive."""
    connectivity = pxest.Connectivity.new_brick(*[1] * pxest.DIM)
    references = sys.getrefcount(connectivity)
    array = getattr(connectivity, name)
    assert not array.flags.writeable
    assert not array.flags.owndata
    assert sys.getrefcount(connectivity) == references + 1
