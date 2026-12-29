import sys

from mpi4py import MPI

import numpy as np
import pytest

from p4est4py import p8est

comm = MPI.COMM_WORLD


def new_lnodes(pxest, forest, degree):
    return pxest.Lnodes(forest, pxest.Ghost(forest, pxest.CONNECT_FULL), degree)


def global_index(lnodes):
    """Global index of each local node."""
    index = lnodes.global_offset + np.arange(lnodes.owned_count)
    return np.append(index, lnodes.nonlocal_nodes)


def assert_one_to_one(lnodes, x):
    """Each node has one place and each place has one node, for all processes together."""
    index = global_index(lnodes)[lnodes.element_nodes]
    rows = np.column_stack([index.ravel(), x.reshape(-1, 3)])
    rows = np.unique(np.concatenate(comm.allgather(rows)), axis=0)
    np.testing.assert_array_equal(rows[:, 0], range(lnodes.global_owned_count.sum()))
    assert len(np.unique(rows[:, 1:], axis=0)) == len(rows)


@pytest.mark.parametrize("degree", [1, 2])
def test_nodes(pxest, connectivity, degree):
    forest = pxest.Forest(comm, connectivity, min_level=2)
    lnodes = new_lnodes(pxest, forest, degree)
    assert lnodes.degree == degree
    assert lnodes.vnodes == (degree + 1) ** pxest.DIM
    assert lnodes.num_local_elements == forest.local_num_quadrants
    assert lnodes.num_local_nodes == lnodes.owned_count + len(lnodes.nonlocal_nodes)
    assert lnodes.global_owned_count[comm.rank] == lnodes.owned_count
    n = 4 * degree
    assert lnodes.global_owned_count.sum() == (2 * n + 1) * (n + 1) ** (pxest.DIM - 1)

    # Nodes in the unit square or cube, x varies fastest
    nodes = np.indices([degree + 1] * pxest.DIM).reshape(pxest.DIM, -1)[::-1].T / degree
    x = forest.quadrants.corners()[:, :1] + np.zeros((lnodes.vnodes, 1))
    x[..., : pxest.DIM] += nodes / 4
    assert_one_to_one(lnodes, x)


@pytest.mark.parametrize("degree", [-1, -2, -3])
def test_faces_edges_corners(pxest, connectivity, degree):
    if degree < -pxest.DIM:
        pytest.skip("only in 3D")
    forest = pxest.Forest(comm, connectivity, min_level=1)
    corners = [pxest.face_corners, np.arange(pxest.CHILDREN)[:, None]]
    if pxest.DIM == 3:
        corners.insert(1, pxest.edge_corners)
    x = forest.quadrants.corners()
    x = np.concatenate([x[:, c].mean(axis=2) for c in corners[:-degree]], axis=1)
    assert_one_to_one(new_lnodes(pxest, forest, degree), x)


def child_number(pxest, quadrants):
    x = quadrants.corners()[:, 0, : pxest.DIM] * 2.0 ** quadrants.level[:, None]
    return x.astype(int) % 2 @ 2 ** np.arange(pxest.DIM)


def hanging_corners(pxest, lnodes, child):
    """All corners of a hanging face or edge except the one that is a corner of the parent."""
    tables = [(pxest.face_corners, lnodes.hanging_face())]
    if pxest.DIM == 3:
        tables.append((pxest.edge_corners, lnodes.hanging_edge()))
    result = np.zeros((len(child), pxest.CHILDREN), bool)
    for table, values in tables:
        for corners, value in zip(table, values.T, strict=True):
            result[:, corners] |= value[:, None] >= 0
    result[np.arange(len(child)), child] = False
    return result


def test_hanging(pxest, forest):
    """Where a corner hangs, the node is at the same corner of the parent."""
    lnodes = new_lnodes(pxest, forest, 1)
    q = forest.quadrants
    hanging = hanging_corners(pxest, lnodes, child_number(pxest, q))
    assert comm.allreduce(np.count_nonzero(hanging)) > 0
    np.testing.assert_array_equal(hanging.any(axis=1), lnodes.face_code != 0)
    assert_one_to_one(lnodes, np.where(hanging[..., None], q.parent().corners(), q.corners()))


def test_part_of_face(pxest, forest):
    """The part of the larger face is the one at the corner that it shares with the parent."""
    child = child_number(pxest, forest.quadrants)
    values = new_lnodes(pxest, forest, 1).hanging_face()
    quadrant, face = np.nonzero(values >= 0)
    corner = pxest.face_corners[face, values[quadrant, face]]
    np.testing.assert_array_equal(corner, child[quadrant])


def test_part_of_edge(forest):
    if not isinstance(forest, p8est.Forest):
        pytest.skip("only in 3D")
    child = child_number(p8est, forest.quadrants)
    values = new_lnodes(p8est, forest, 1).hanging_edge()
    quadrant, edge = np.nonzero((values >= 0) & (values < 4))
    corner = p8est.edge_corners[edge, values[quadrant, edge] % 2]
    np.testing.assert_array_equal(corner, child[quadrant])


def test_share_owned(pxest, forest):
    lnodes = new_lnodes(pxest, forest, 2)
    index = global_index(lnodes)
    u = np.where(np.arange(len(index)) < lnodes.owned_count, index, -1.0)
    lnodes.share_owned(u)
    np.testing.assert_array_equal(u, index)


def test_share_sum(pxest, forest):
    lnodes = new_lnodes(pxest, forest, 2)
    index = global_index(lnodes)
    u = index * (comm.rank + 1.0)
    every = np.zeros(lnodes.global_owned_count.sum())
    every[index] = u
    lnodes.share_sum(u)
    np.testing.assert_array_equal(u, comm.allreduce(every)[index])


@pytest.mark.parametrize("name", ["share_owned", "share_sum"])
def test_wrong_node_data(pxest, forest, name):
    lnodes = new_lnodes(pxest, forest, 1)
    share = getattr(lnodes, name)
    with pytest.raises(ValueError, match="one value for each local node"):
        share(np.zeros(lnodes.num_local_nodes + 1))
    # A copy would be changed instead of these
    with pytest.raises(TypeError, match="incompatible function arguments"):
        share(np.zeros(lnodes.num_local_nodes, np.float32))
    with pytest.raises(TypeError, match="incompatible function arguments"):
        share(np.zeros((lnodes.num_local_nodes + 2, 2))[:, 0])


def test_not_balanced(pxest, connectivity):
    forest = pxest.Forest(comm, connectivity)
    forest.refine(lambda q: (q.which_tree == 0) & (q.level < 3) & (q.y == 0), recursive=True)
    with pytest.raises(ValueError, match="not balanced"):
        new_lnodes(pxest, forest, 1)
    forest.balance(pxest.CONNECT_ALMOST)
    new_lnodes(pxest, forest, 1)


def test_wrong_ghost(pxest, connectivity, forest):
    other = pxest.Forest(comm, connectivity)
    with pytest.raises(ValueError, match="not that of the forest"):
        pxest.Lnodes(forest, pxest.Ghost(other, pxest.CONNECT_FULL), 1)
    with pytest.raises(ValueError, match="needs CONNECT_FULL"):
        pxest.Lnodes(forest, pxest.Ghost(forest, pxest.CONNECT_FACE), 1)
    ghost = pxest.Ghost(forest, pxest.CONNECT_FULL)
    forest.refine(np.ones(forest.local_num_quadrants, bool))
    with pytest.raises(ValueError, match="not that of the forest"):
        pxest.Lnodes(forest, ghost, 1)


@pytest.mark.parametrize("degree", [0, -4])
def test_invalid_degree(pxest, forest, degree):
    with pytest.raises(ValueError, match="degree must be positive or between"):
        new_lnodes(pxest, forest, degree)


@pytest.mark.parametrize(
    "name", ["global_owned_count", "nonlocal_nodes", "element_nodes", "face_code"]
)
def test_views(pxest, forest, name):
    """The arrays are read-only and keep the nodes alive."""
    lnodes = new_lnodes(pxest, forest, 1)
    references = sys.getrefcount(lnodes)
    array = getattr(lnodes, name)
    assert not array.flags.writeable
    assert not array.flags.owndata
    assert sys.getrefcount(lnodes) == references + 1
