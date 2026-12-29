import runpy
from pathlib import Path

import pytest

pytest.importorskip("pyvista")
DEMOS = sorted((Path(__file__).parents[1] / "demo").glob("demo_*.py"))


@pytest.mark.parametrize("path", DEMOS, ids=lambda path: path.stem)
def test_demo(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(path), run_name="__main__")
