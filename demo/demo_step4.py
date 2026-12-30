"""Poisson's equation with linear finite elements, after p4est_step4.c and p8est_step4.c.

The forest has hanging nodes. Their value is the mean of the values at the nodes of the larger face
or edge. The results are those of the programs in C, which also write the forest to VTK files, here
``step4-2d.pvtu`` and ``step4-3d.pvtu``. Run it with::

    mpiexec -n 3 python -m mpi4py demo_step4.py
"""

from functools import reduce

from mpi4py import MPI

import numpy as np

from p4est4py import p4est, p8est

comm = MPI.COMM_WORLD


def uexact(x):
    return np.prod(4 * x * (1 - x), axis=1)


def rhs(x):
    """Minus the Laplacian of the exact solution."""
    s = 4 * x * (1 - x)
    return sum(8 * np.prod(np.delete(s, i, axis=1), axis=1) for i in range(x.shape[1]))


def refined_forest(pxest):
    """Divide the unit square or cube around a small block."""
    center = np.array([11, 5, 13])[: pxest.DIM] / 16

    def near_block(q):
        distance = np.abs(q.midpoint()[:, : pxest.DIM] - center).max(axis=1)
        return (distance < 1 / 16 + 0.5 ** (q.level + 1)) & (q.level < 5)

    connectivity = pxest.Connectivity.new_brick(*[1] * pxest.DIM)
    forest = pxest.Forest(comm, connectivity)
    forest.refine(near_block, recursive=True)
    forest.balance(pxest.CONNECT_FULL)
    forest.partition()
    return forest


def interpolation(pxest, lnodes):
    """Create a matrix for each quadrant, from the values of its nodes to those at its corners."""
    matrix = np.tile(np.eye(pxest.CHILDREN), (lnodes.num_local_elements, 1, 1))
    sides = [(pxest.face_corners, lnodes.hanging_face())]
    if pxest.DIM == 3:
        sides.append((pxest.edge_corners, lnodes.hanging_edge()))
    for corners, part in sides:
        # A hanging face or edge has one corner in common with the larger one. The opposite corner
        # is in the middle of the larger one. An edge with the value 4 is not part of a larger edge.
        quadrant, i = np.nonzero((part >= 0) & (part < 4))
        n = corners.shape[1]
        middle = corners[i, n - 1 - part[quadrant, i] % n]
        matrix[quadrant, middle] = 0
        matrix[quadrant[:, None], middle[:, None], corners[i]] = 1 / n
    return matrix


def solve_poisson(pxest):
    dim, forest = pxest.DIM, refined_forest(pxest)
    forest.write_vtk(f"step4-{dim}d")
    lnodes = pxest.Lnodes(forest, pxest.Ghost(forest, pxest.CONNECT_FULL), 1)
    q, nodes, owned = forest.quadrants, lnodes.element_nodes, slice(lnodes.owned_count)
    transform = interpolation(pxest, lnodes)

    # Where a corner hangs, the node is at the same corner of the parent
    hanging = transform.diagonal(axis1=1, axis2=2) < 1
    x = np.empty((lnodes.num_local_nodes, 3))
    x[nodes] = np.where(hanging[..., None], q.parent().corners(), q.corners())
    x = x[:, :dim]
    boundary = ((x == 0) | (x == 1)).any(axis=1)

    # Mass and stiffness matrix of each quadrant are products of those of an interval
    m, s = np.array([[2, 1], [1, 2]]) / 6, np.array([[1, -1], [-1, 1]])
    mass = reduce(np.kron, [m] * dim)
    stiffness = sum(reduce(np.kron, [m] * i + [s] + [m] * (dim - 1 - i)) for i in range(dim))
    length = 0.5 ** q.level[:, None, None]
    mass = transform.transpose(0, 2, 1) @ (length**dim * mass) @ transform
    stiffness = transform.transpose(0, 2, 1) @ (length ** (dim - 2) * stiffness) @ transform

    def multiply_matrix(matrix, v):
        out = np.zeros_like(v)
        np.add.at(out, nodes, np.einsum("kij,kj->ki", matrix, v[nodes]))
        lnodes.share_sum(out)
        out[boundary] = 0
        return out

    def dot(v, w):
        return comm.allreduce(v[owned] @ w[owned])

    # Conjugate gradient method, all vectors are 0 at the boundary
    r = multiply_matrix(mass, np.where(boundary, 0, rhs(x)))
    u, p, rr = np.zeros_like(r), r.copy(), dot(r, r)
    limit, iterations = 1e-12 * rr, 0
    while rr > limit:
        Ap = multiply_matrix(stiffness, p)
        alpha = rr / dot(p, Ap)
        u += alpha * p
        r -= alpha * Ap
        rr, previous = dot(r, r), rr
        p = r + rr / previous * p
        iterations += 1

    difference = u - uexact(x)
    error = np.sqrt(dot(difference, multiply_matrix(mass, difference)))
    return forest.global_num_quadrants, iterations, error


for module, expected in ((p4est, (82, 19, 0.0337911)), (p8est, (435, 30, 0.0280666))):
    result = solve_poisson(module)
    assert np.allclose(result, expected, rtol=1e-5, atol=0)
    if comm.rank == 0:
        quadrants, iterations, error = result
        print(f"{module.DIM}D: {quadrants} quadrants, {iterations} iterations, error {error:g}")
