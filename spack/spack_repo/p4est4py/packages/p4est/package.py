from spack.package import *
from spack_repo.builtin.build_systems.cmake import CMakePackage


class P4est(CMakePackage):
    """Parallel adaptive quadtrees and octrees.

    Built by CMake, unlike the recipe of Spack: autotools installs no CMake package.
    """

    homepage = "https://www.p4est.org"
    url = "https://p4est.github.io/release/p4est-2.8.8.tar.gz"

    license("GPL-2.0-or-later")

    version("2.8.8", sha256="1ac49b9ff6d73d4fe6a4bea3a90f01330b98115e7371f02b4620494c40757196")

    variant("mpi", default=True, description="Enable MPI")

    depends_on("c", type="build")
    depends_on("cmake@3.15:", type="build")
    depends_on("mpi", when="+mpi")
    depends_on("zlib-api")

    def cmake_args(self):
        return [
            self.define("BUILD_SHARED_LIBS", True),
            self.define("P4EST_BUILD_EXAMPLES", False),
            self.define("P4EST_BUILD_TESTING", False),
            self.define("SC_BUILD_EXAMPLES", False),
            self.define("SC_BUILD_TESTING", False),
            self.define_from_variant("SC_ENABLE_MPI", "mpi"),
        ]
