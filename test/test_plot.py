from mpi4py import MPI

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")
from p4est4py import plot  # noqa: E402

comm = MPI.COMM_WORLD
pv.OFF_SCREEN = True


def test_grid(pxest, connectivity):
    forest = pxest.Forest(comm, connectivity, min_level=1)
    forest.refine(lambda q: q.midpoint()[:, 0] < 1)
    quadrants = forest.quadrants
    grid = plot.grid(quadrants.corners())
    size = grid.compute_cell_sizes()["Area" if pxest.DIM == 2 else "Volume"]
    np.testing.assert_allclose(grid.cell_centers().points, quadrants.midpoint())
    np.testing.assert_allclose(size, 0.5 ** (pxest.DIM * quadrants.level))


def drawn(plotter, color):
    """Label and midpoint of everything with this color."""
    actors = [actor for actor in plotter.actors.values() if isinstance(actor, pv.Actor)]
    meshes = [actor.mapper.dataset for actor in actors if actor.prop.color == color]
    meshes = [mesh for mesh in meshes if isinstance(mesh, pv.UnstructuredGrid)]
    label = [mesh.cell_data["label"] for mesh in meshes]
    x = [mesh.cell_centers().points for mesh in meshes]
    return np.concatenate([[], *label]).astype(int), np.concatenate([np.empty((0, 3)), *x])


def test_quadrants(pxest, forest):
    ghost = pxest.Ghost(forest, pxest.CONNECT_FULL)
    plotter = plot.forest(forest, ghost)
    n = forest.local_num_quadrants
    label, x = drawn(plotter, "black")
    np.testing.assert_array_equal(label, np.arange(n))
    np.testing.assert_allclose(x, forest.quadrants.midpoint())
    label, x = drawn(plotter, "pink")
    np.testing.assert_array_equal(label, n + np.arange(len(ghost.ghosts)))
    np.testing.assert_allclose(x, ghost.ghosts.midpoint(), atol=1e-14)


@pytest.mark.parametrize("degree", [-3, -2, -1, 1, 2, 3])
def test_nodes(pxest, forest, degree):
    """Each node has one place and each place has one node, for all processes together."""
    if degree < -pxest.DIM:
        pytest.skip("only in 3D")
    ghost = pxest.Ghost(forest, pxest.CONNECT_FULL)
    lnodes = pxest.Lnodes(forest, ghost, degree)
    owned = lnodes.global_offset + np.arange(lnodes.owned_count)
    index = np.append(owned, lnodes.nonlocal_nodes)
    plotter = plot.forest(forest, ghost, lnodes, labels=index)
    black, x = drawn(plotter, "black")
    pink, y = drawn(plotter, "pink")
    np.testing.assert_array_equal(np.sort(black), owned)
    np.testing.assert_array_equal(np.sort(pink), np.sort(lnodes.nonlocal_nodes))
    rows = np.column_stack([np.append(black, pink), np.append(x, y, axis=0).round(9)])
    rows = np.unique(np.concatenate(comm.allgather(rows)), axis=0)
    np.testing.assert_array_equal(rows[:, 0], np.arange(lnodes.global_owned_count.sum()))
    assert len(np.unique(rows[:, 1:], axis=0)) == len(rows)


def test_no_quadrants(pxest, connectivity):
    """With more than two processes some have no quadrants."""
    forest = pxest.Forest(comm, connectivity)
    plotter = plot.forest(forest)
    assert len(drawn(plotter, "black")[0]) == forest.local_num_quadrants


def test_plotter(pxest, forest):
    plotter = pv.Plotter()
    assert plot.forest(forest, plotter=plotter) is plotter
