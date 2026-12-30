"""The name p4est4py as a forest, this is the banner of the README.

The forest is refined around the letters level by level and distributed evenly after each step.
The picture ``banner.png`` shows one level after the other, every process has its own color. The
outlines of the letters come from Matplotlib and the animation from Pillow, both are installed with
PyVista. Run it with::

    mpiexec -n 8 python -m mpi4py demo_banner.py
"""

from mpi4py import MPI

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from PIL import Image, ImageDraw

from p4est4py import p4est, plot

comm = MPI.COMM_WORLD
min_level, max_level = 2, 7

# The letters, 3.5 wide, in the middle of a brick of 4 x 1 trees
font = FontProperties(family="DejaVu Sans Mono", weight="bold")
text = TextPath((0, 0), "p4est4py", prop=font)
outlines = [Path(polygon) for polygon in text.to_polygons()]
box = text.get_extents()
scale = 3.5 / box.width
shift = [2, 0.5] - scale * (box.min + box.max) / 2


def in_letters(points):
    """A point inside of an even number of outlines is in the hole of a letter, or outside."""
    points = (points[:, :2] - shift) / scale
    return sum(outline.contains_points(points) for outline in outlines) % 2 == 1


def at_outline(q):
    """Mark the quadrants that are partly inside of a letter, with 5 x 5 points in each one."""
    corners = q.corners()
    lower, side = corners[:, :1], corners[:, 3:] - corners[:, :1]
    grid = np.array([[i, j, 0] for i in range(5) for j in range(5)]) / 4
    inside = in_letters((lower + side * grid).reshape(-1, 3)).reshape(len(q), -1)
    return inside.any(axis=1) & ~inside.all(axis=1)


forest = p4est.Forest(comm, p4est.Connectivity.new_brick(4, 1), min_level=min_level)
levels = [comm.gather(forest.quadrants.corners())]
for _ in range(min_level, max_level):
    forest.refine(at_outline)
    forest.balance(p4est.CONNECT_FULL)
    forest.partition()
    levels.append(comm.gather(forest.quadrants.corners()))

if comm.rank == 0:
    # Jet of ParaView
    jet = [(0, 0, 0.5625), (0, 0, 1), (0, 1, 1), (0.5, 1, 0.5), (1, 1, 0), (1, 0, 0), (0.5, 0, 0)]
    positions = np.array([0, 7, 23, 31, 39, 55, 63]) / 63
    palette = LinearSegmentedColormap.from_list("", list(zip(positions, jet)))
    colors = palette(np.linspace(0, 1, comm.size))
    size = (2048, 512)
    frames = []
    for corners in levels:
        grid = plot.grid(np.concatenate(corners))
        process = np.repeat(np.arange(comm.size), [len(c) for c in corners])
        inside = in_letters(grid.cell_centers().points)
        grid.cell_data["color"] = np.where(inside[:, None], to_rgba("white"), colors[process])
        plotter = pv.Plotter(off_screen=True, window_size=size)
        plotter.add_mesh(
            grid,
            scalars="color",
            rgba=True,
            lighting=False,
            show_edges=True,
            edge_color="black",
            edge_opacity=0.7,
        )
        plotter.camera.tight()
        frames.append(Image.fromarray(plotter.screenshot()))
        plotter.close()
        print(f"{len(process)} quadrants, per process {np.bincount(process, minlength=comm.size)}")

    # Round the corners
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).rounded_rectangle([(0, 0), size], radius=32, fill=255)
    for frame in frames:
        frame.putalpha(mask)

    # The last level comes first and stays longer. A program without animations shows only this.
    frames[-1].save(
        "banner.png",
        save_all=True,
        append_images=frames[:-1],
        duration=[4800] + [600] * (len(frames) - 1),
        loop=0,
    )
