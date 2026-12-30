<p align="center">
  <a href="https://schnellerhase.github.io/p4est4py/"><img src="https://raw.githubusercontent.com/schnellerhase/p4est4py/main/doc/banner.png" alt="p4est4py" width="100%"></a>
</p>

<p align="center">
  <b>Parallel adaptive quadtrees and octrees in Python, based on <a href="https://github.com/cburstedde/p4est">p4est</a>.</b>
</p>

<p align="center">
  <a href="https://github.com/schnellerhase/p4est4py/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/schnellerhase/p4est4py/ci.yml?branch=main&label=ci" alt="State of the CI"></a>
  <a href="https://schnellerhase.github.io/p4est4py/"><img src="https://img.shields.io/badge/docs-online-001eff" alt="Documentation"></a>
  <a href="https://github.com/schnellerhase/p4est4py/blob/main/pyproject.toml"><img src="https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fschnellerhase%2Fp4est4py%2Fmain%2Fpyproject.toml&color=00b0ff" alt="Versions of Python"></a>
  <a href="https://github.com/schnellerhase/p4est4py/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-GPL--2.0--or--later-ffa000" alt="License"></a>
</p>

<p align="center">
  <a href="https://schnellerhase.github.io/p4est4py/installation.html">Installation</a> ·
  <a href="https://schnellerhase.github.io/p4est4py/demos.html">Demos</a> ·
  <a href="https://schnellerhase.github.io/p4est4py/api.html">API</a> ·
  <a href="https://schnellerhase.github.io/p4est4py/design.html">Design</a>
</p>

<p align="center">
  <sub>p4est4py computed the banner in <a href="https://github.com/schnellerhase/p4est4py/blob/main/demo/demo_banner.py">demo_banner.py</a>: eight processes refine a forest around the letters, and each one has its own color.</sub>
</p>

## Installation

p4est4py is compiled from source. It needs p4est 2.8.7 or later (built by CMake, with MPI), a compiler for C++20, CMake and
Python 3.11 or later.

```shell
pip install ".[plot]"
```

> [!NOTE]
> p4est, mpi4py and p4est4py have to use the same MPI library.

The [installation page](https://schnellerhase.github.io/p4est4py/installation.html) explains how to

- [compile p4est](https://schnellerhase.github.io/p4est4py/installation.html#pip) for `pip`,
- install all of it with [Spack](https://schnellerhase.github.io/p4est4py/installation.html#spack),
- work in the [development container](https://schnellerhase.github.io/p4est4py/installation.html#development-container).

## Documentation

The documentation is at [schnellerhase.github.io/p4est4py](https://schnellerhase.github.io/p4est4py/).

- [Demos](https://schnellerhase.github.io/p4est4py/demos.html) are programs to start with.
- [API](https://schnellerhase.github.io/p4est4py/api.html) lists the classes and functions of each module.
- [Design](https://schnellerhase.github.io/p4est4py/design.html) explains how the bindings are built.
- [AGENTS.md](https://github.com/schnellerhase/p4est4py/blob/main/AGENTS.md) has the rules for changes, read it before you open a pull request.

## License

GNU General Public License, version 2 or later, as p4est.
