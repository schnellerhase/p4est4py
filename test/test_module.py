from pathlib import Path

import p4est4py
from p4est4py import p8est


def test_version(pxest):
    assert pxest.version()[0].isdigit()


def test_stub(pxest):
    """The type stub is installed, mypy does not notice if it is missing."""
    name = pxest.__name__.split(".")[-1]
    assert Path(p4est4py.__file__).with_name(f"{name}.pyi").exists()


def test_constants(pxest):
    dim = 3 if pxest is p8est else 2
    assert pxest.DIM == dim
    assert pxest.CHILDREN == 2**dim
    assert pxest.HALF == 2 ** (dim - 1)
    assert pxest.FACES == 2 * dim
    assert pxest.QMAXLEVEL < pxest.MAXLEVEL
    assert pxest.ROOT_LEN == 2**pxest.MAXLEVEL


def test_connect_type(pxest):
    almost = pxest.CONNECT_EDGE if pxest is p8est else pxest.CONNECT_FACE
    assert pxest.CONNECT_ALMOST is almost
    assert pxest.CONNECT_FULL is pxest.CONNECT_CORNER
    assert pxest.ConnectType.CONNECT_ALMOST is pxest.CONNECT_ALMOST
    assert pxest.ConnectType.CONNECT_FULL is pxest.CONNECT_FULL


def test_face_corners(pxest):
    dim = pxest.DIM
    faces = [[c for c in range(2**dim) if c >> f // 2 & 1 == f % 2] for f in range(2 * dim)]
    assert pxest.face_corners.tolist() == faces
    assert not pxest.face_corners.flags.writeable


def test_edges():
    assert p8est.EDGES == 12
    assert p8est.edge_corners.shape == (12, 2)
    assert not p8est.edge_corners.flags.writeable
