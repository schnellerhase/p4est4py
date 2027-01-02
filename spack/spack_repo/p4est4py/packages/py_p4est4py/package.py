from spack.package import *
from spack_repo.builtin.build_systems.python import PythonPackage


class PyP4est4py(PythonPackage):
    """Parallel adaptive quadtrees and octrees in Python, based on p4est."""

    homepage = "https://github.com/schnellerhase/p4est4py"
    git = "https://github.com/schnellerhase/p4est4py.git"

    maintainers("schnellerhase")

    license("GPL-2.0-or-later")

    version("main", branch="main")

    import_modules = ("p4est4py", "p4est4py.p4est", "p4est4py.p8est")

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("cmake@3.26:", type="build")
    depends_on("py-nanobind@2.15:", type="build")
    depends_on("py-scikit-build-core@0.12:", type="build")

    depends_on("mpi")
    depends_on("p4est@2.8.7: +mpi build_system=cmake")

    with default_args(type=("build", "run")):
        depends_on("python@3.11:")
        depends_on("py-mpi4py@4:")
        depends_on("py-numpy@2:")
