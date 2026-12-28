from pathlib import Path

import p4est4py


def test_version(pxest):
    assert pxest.version()[0].isdigit()


def test_stub(pxest):
    """The type stub is installed, mypy does not notice if it is missing."""
    name = pxest.__name__.split(".")[-1]
    assert Path(p4est4py.__file__).with_name(f"{name}.pyi").exists()
