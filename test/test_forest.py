from mpi4py import MPI

import numpy as np
import pytest
from conftest import touch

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


def test_coarsen(pxest, connectivity):
    """The result says which quadrants each new one replaces."""
    forest = pxest.Forest(comm, connectivity, min_level=1)
    checksum = forest.checksum()
    forest.refine(lambda q: q.x == 0)
    forest.partition()
    old = forest.quadrants
    first = forest.coarsen(old.level == 2)
    assert forest.checksum() == checksum
    assert first[-1] == len(old)
    np.testing.assert_array_equal(forest.quadrants.x, old.x[first[:-1]])
    sizes = np.where(old.level[first[:-1]] == 2, pxest.CHILDREN, 1)
    np.testing.assert_array_equal(np.diff(first), sizes)


def test_coarsen_needs_all_children(pxest, connectivity):
    forest = pxest.Forest(comm, connectivity, min_level=1)
    forest.partition()
    forest.coarsen(global_index(forest) % pxest.CHILDREN > 0)
    assert forest.global_num_quadrants == 2 * pxest.CHILDREN


@pytest.mark.parametrize("name", ["CONNECT_FACE", "CONNECT_ALMOST", "CONNECT_FULL"])
def test_balance(pxest, name):
    """Compare the levels of all quadrants that touch."""
    dim = pxest.DIM
    connectivity = pxest.Connectivity.new_brick(*[2, 1, 2][:dim])
    forest = pxest.Forest(comm, connectivity)
    point = np.array([14, 2, 14])[:dim] / 16

    def around_point(q):
        x = q.corners()[..., :dim]
        return (x[:, 0] <= point).all(axis=1) & (point < x[:, -1]).all(axis=1) & (q.level < 4)

    forest.refine(around_point, recursive=True)
    old = forest.quadrants
    index = forest.balance(getattr(pxest, name))
    x, x_old = forest.quadrants.corners(), old.corners()[index]
    assert (x_old[:, 0] <= x[:, 0]).all()
    assert (x[:, -1] <= x_old[:, -1]).all()

    x = np.concatenate(comm.allgather(x))[..., :dim]
    level = np.concatenate(comm.allgather(forest.quadrants.level))
    neighbors = touch(
        x, x, {"CONNECT_FACE": 1, "CONNECT_ALMOST": dim - 1, "CONNECT_FULL": dim}[name]
    )
    assert np.abs(level[:, None] - level)[neighbors].max() == 1


def global_index(forest):
    """Global indices of the local quadrants."""
    first = forest.global_first_quadrant
    return np.arange(first[comm.rank], first[comm.rank + 1])


@pytest.mark.parametrize("dtype", [np.bool_, np.int64, np.float32, np.complex128])
def test_partition(pxest, connectivity, dtype):
    """Send data that depend on the global index."""

    def data():
        return (global_index(forest)[:, None] % [7, 2]).astype(dtype)

    forest = pxest.Forest(comm, connectivity, min_level=2)
    forest.refine(lambda q: q.which_tree == 0)
    checksum = forest.checksum()
    u = data()
    transfer = forest.partition(allow_for_coarsening=False)
    v = transfer.fixed(u)
    assert v.dtype == dtype
    np.testing.assert_array_equal(v, data())
    sizes = np.diff(forest.global_first_quadrant)
    assert sizes.max() - sizes.min() <= 1
    assert forest.checksum() == checksum


def test_weights(pxest, connectivity):
    """All the work is in the first quadrants, one for each process."""
    forest = pxest.Forest(comm, connectivity, min_level=3)
    weights = (global_index(forest) < comm.size).astype(np.int32)
    forest.partition(weights=weights, allow_for_coarsening=False)
    np.testing.assert_array_equal(forest.global_first_quadrant[:-1], range(comm.size))


def test_allow_for_coarsening(pxest, connectivity):
    """By default the children of a quadrant stay together."""
    forest = pxest.Forest(comm, connectivity, min_level=1)
    forest.partition()
    assert not (forest.global_first_quadrant % pxest.CHILDREN).any()


def test_wrong_weights(pxest, connectivity):
    forest = pxest.Forest(comm, connectivity, min_level=2)
    n = forest.local_num_quadrants
    with pytest.raises(ValueError, match="one weight for each quadrant"):
        forest.partition(weights=np.ones(n + 1, np.int32))
    with pytest.raises(ValueError, match="must not be negative"):
        forest.partition(weights=-np.ones(n, np.int32))
    with pytest.raises(TypeError, match="incompatible function arguments"):
        forest.partition(weights=np.ones(n))


def test_wrong_rows(pxest, connectivity):
    transfer = pxest.Forest(comm, connectivity, min_level=2).partition()
    with pytest.raises(ValueError, match="one row for each quadrant"):
        transfer.fixed(np.zeros((1, 1000)))
    with pytest.raises(ValueError, match="one row for each quadrant"):
        transfer.fixed(np.array(1.0))
    with pytest.raises(TypeError, match="incompatible function arguments"):
        transfer.fixed(np.array([None]))
    # A copy would be sent instead of these
    with pytest.raises(TypeError, match="incompatible function arguments"):
        transfer.fixed(np.zeros((2, 2), order="F"))
    with pytest.raises(TypeError, match="incompatible function arguments"):
        transfer.fixed(np.zeros((2, 2))[:, 0])


def test_write_vtk(pxest, forest, tmp_path):
    """The file of each process has its quadrants, in their order."""
    pv = pytest.importorskip("pyvista")
    name = comm.bcast(tmp_path) / "forest"
    forest.write_vtk(str(name))
    quadrants = forest.quadrants
    grid = pv.read(f"{name}_{comm.rank:04d}.vtu")
    size = grid.compute_cell_sizes()["Area" if pxest.DIM == 2 else "Volume"]
    # The points are stored as float32
    np.testing.assert_allclose(grid.cell_centers().points, quadrants.midpoint(), atol=1e-6)
    np.testing.assert_allclose(size, (0.95 * 0.5**quadrants.level) ** pxest.DIM, rtol=1e-5)
    np.testing.assert_array_equal(grid["treeid"], quadrants.which_tree)
    np.testing.assert_array_equal(grid["level"], quadrants.level)
    np.testing.assert_array_equal(grid["mpirank"], comm.rank)
    comm.Barrier()  # until all files are written
    assert pv.read(f"{name}.pvtu").n_cells == forest.global_num_quadrants


def test_write_vtk_no_quadrants(pxest, connectivity, tmp_path):
    """With more than two processes some have no quadrants."""
    pv = pytest.importorskip("pyvista")
    name = comm.bcast(tmp_path) / "forest"
    forest = pxest.Forest(comm, connectivity)
    forest.write_vtk(str(name))
    assert pv.read(f"{name}_{comm.rank:04d}.vtu").n_cells == forest.local_num_quadrants


def test_write_vtk_error(pxest, connectivity, tmp_path):
    forest = pxest.Forest(comm, connectivity)
    with pytest.raises(RuntimeError, match="could not be written"):
        forest.write_vtk(str(tmp_path / "missing" / "forest"))
