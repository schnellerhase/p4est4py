"""Plots of a forest and its nodes with PyVista.

The style is that of `febug <https://github.com/nate-sime/febug>`_: what this process owns is
black, the rest is pink. No function is collective, each process draws its own part of the forest.
"""

from collections.abc import Iterable
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
import pyvista as pv

from p4est4py import p4est, p8est

Forest: TypeAlias = p4est.Forest | p8est.Forest
Ghost: TypeAlias = p4est.Ghost | p8est.Ghost
Lnodes: TypeAlias = p4est.Lnodes | p8est.Lnodes
# Numbers and corners of quadrants, faces, ...
_Entities: TypeAlias = Iterable[tuple[npt.NDArray[np.integer], npt.NDArray[np.float64]]]

# VTK cell for each number of corners, and the order of its corners
_CELLS = {
    1: (pv.CellType.VERTEX, [0]),
    2: (pv.CellType.LINE, [0, 1]),
    4: (pv.CellType.QUAD, [0, 1, 3, 2]),
    8: (pv.CellType.HEXAHEDRON, [0, 1, 3, 2, 4, 5, 7, 6]),
}


def forest(
    forest: Forest,
    ghost: Ghost | None = None,
    lnodes: Lnodes | None = None,
    *,
    labels: npt.NDArray[np.integer] | None = None,
    plotter: pv.Plotter | None = None,
) -> pv.Plotter:
    """Plot the quadrants or, with ``lnodes``, the nodes, each with a label.

    Nodes of a negative degree are faces, edges and corners. Hanging ones are not drawn, but the
    larger ones that they are part of. At a periodic boundary each node is drawn on one side.

    Args:
        forest: Forest.
        ghost: Ghost layer, to plot its quadrants as well.
        lnodes: Nodes of the forest.
        labels: Label of each quadrant, followed by those of the ghosts, or of each node. By
            default the local number.
        plotter: Plotter to add to, by default a new one.

    Returns:
        The plotter.
    """
    plotter = plotter or pv.Plotter()
    quadrants = forest.quadrants
    corners = quadrants.corners()
    if ghost is not None:
        corners = np.append(corners, ghost.ghosts.corners(), axis=0)
    if lnodes is None:
        entities: _Entities = [(np.arange(len(corners)), corners)]
        num_owned = forest.local_num_quadrants
    else:
        _draw(plotter, corners, "lightgrey")
        entities = _nodes(lnodes, corners[: len(quadrants)], quadrants.parent().corners())
        num_owned = lnodes.owned_count
    for number, corners in entities:
        text = number if labels is None else labels[number]
        for color, mask in ("pink", number >= num_owned), ("black", number < num_owned):
            _draw(plotter, corners[mask], color, text[mask])

    if forest.connectivity.vertices[:, 2].any():
        # In the default direction (1, 1, 1) labels cover each other
        plotter.view_vector((5.0, -6.0, 3.0))
    else:
        plotter.view_xy()
    return plotter


def grid(corners: npt.NDArray[np.float64]) -> pv.UnstructuredGrid:
    """Create a grid with one cell for each quadrant, in the same order.

    Args:
        corners: Corners of each quadrant, as returned by ``Quadrants.corners``.

    Returns:
        The grid. Its cells share no points.
    """
    n, size, _ = corners.shape
    cell_type, order = _CELLS[size]
    cells = np.arange(n * size).reshape(n, size)[:, order]
    return pv.UnstructuredGrid({cell_type: cells}, corners.reshape(-1, 3))


def _nodes(
    lnodes: Lnodes, quadrants: npt.NDArray[np.float64], parents: npt.NDArray[np.float64]
) -> _Entities:
    """Local number and corners of each node, for faces, edges and corners in turn.

    The arrays are the corners of the local quadrants and of their parents.
    """
    module = p4est if isinstance(lnodes, p4est.Lnodes) else p8est
    dim, degree = module.DIM, lnodes.degree
    unit = np.arange(2**dim)[:, None] >> np.arange(dim) & 1  # corners of the unit square or cube
    sides = [(unit[module.face_corners], lnodes.hanging_face() >= 0)]
    if isinstance(lnodes, p8est.Lnodes) and degree != -1:
        sides.append((unit[p8est.edge_corners], lnodes.hanging_edge() >= 0))

    # Corners of the nodes in the unit square or cube, in the order of element_nodes
    shapes: list[npt.NDArray[np.number]]
    if degree > 0:
        shapes = [np.indices([degree + 1] * dim).reshape(dim, -1)[::-1].T[:, None] / degree]
    else:
        shapes = [*(side for side, _ in sides), unit[:, None]][:-degree]

    end = 0
    for shape in shapes:
        start, end = end, end + len(shape)
        number = lnodes.element_nodes[:, start:end]
        # What is on a hanging side is a node of the parent
        hangs = np.zeros(number.shape, bool)
        for side, hanging in sides:
            low, high = side.min(axis=1)[:, None, None], side.max(axis=1)[:, None, None]
            hangs |= hanging @ ((low <= shape) & (shape <= high)).all(axis=(2, 3))
        # Bilinear or trilinear map to the quadrant or its parent
        weights = np.where(unit, shape[..., None, :], 1 - shape[..., None, :]).prod(axis=-1)
        corners = np.where(
            hangs[..., None, None], weights @ parents[:, None], weights @ quadrants[:, None]
        )
        number, first = np.unique(number, return_index=True)
        yield number, corners.reshape(-1, *corners.shape[2:])[first]


def _draw(
    plotter: pv.Plotter,
    corners: npt.NDArray[np.float64],
    color: str,
    labels: npt.NDArray[np.integer] | None = None,
) -> None:
    if len(corners) == 0:  # refused by PyVista
        return
    mesh = grid(corners)
    actor = plotter.add_mesh(
        mesh,
        style="wireframe",
        color=color,
        line_width=1 if labels is None else 2,
        point_size=8,
        lighting=False,  # otherwise pink becomes brown
    )
    # Show the last one of several lines in the same place
    layer = -len(plotter.actors)
    actor.mapper.resolve = "polygon_offset"
    actor.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(layer, layer)
    if labels is not None:
        mesh.cell_data["label"] = labels
        plotter.add_point_labels(
            mesh.cell_centers(),
            "label",
            name=actor.name,  # the default name is not unique
            point_color="grey" if color == "black" else color,
            point_size=15,
            font_size=12,
            bold=False,
            shape_color="white",
            text_color="black",
            always_visible=True,
        )
