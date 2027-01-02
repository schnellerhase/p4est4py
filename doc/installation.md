# Installation

p4est4py is compiled from source. It needs

- p4est 2.8.7 or later with MPI, in 2D and 3D, built by CMake (its autotools build installs no CMake package),
- a compiler for C++20, CMake 3.26 or later,
- Python 3.11 or later.

p4est, mpi4py and p4est4py have to use the same MPI library. The import fails with an explanation if mpi4py uses another one.

## pip

```shell
pip install .
```

`pip install ".[plot]"` also installs PyVista for the plots.

CMake finds p4est if it is installed in a standard place, or if its prefix is in the environment variable
`CMAKE_PREFIX_PATH`. To compile p4est:

```shell
git clone --branch v2.8.8 --recurse-submodules https://github.com/cburstedde/p4est.git
cmake -S p4est -B p4est-build \
  -DSC_ENABLE_MPI=ON \
  -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/path/to/prefix
cmake --build p4est-build
cmake --install p4est-build
```

The wheels of mpi4py usually work with the MPI library of the system. If they do not, compile mpi4py with
`pip install --force-reinstall --no-cache-dir --no-binary mpi4py mpi4py`.

## Spack

The repository of p4est4py is also a package repository of Spack. The first command selects recipes with nanobind 2.15, which
those of Spack 1.2 do not have:

```shell
spack repo update --tag v2026.10.1 builtin
spack repo add --path spack/spack_repo/p4est4py https://github.com/schnellerhase/p4est4py.git
spack install py-p4est4py
```

It has its own recipe of p4est: that of Spack, with a build by CMake in addition.

## Development container

The container has all dependencies, and p4est with its assertions. Open the repository in an editor that supports
[development containers](https://containers.dev), or use its command line tool:

```shell
devcontainer up --workspace-folder .
devcontainer exec --workspace-folder . bash
```

After a change, install p4est4py again and run the tests:

```shell
pip install ".[plot]"
mpiexec -n 2 python -m mpi4py -m pytest
```

## Documentation

These pages are built with Python 3.14 or later:

```shell
pip install --group doc ".[plot]"
sphinx-build doc doc/_build
```
