# Instructions for agents

These are the rules for changes to p4est4py, for coding agents and for everyone else. Read
[doc/design.md](doc/design.md) first: it explains the names, the memory, and the arrays that replace callbacks.

## Scope

- A small interface that is simple and correct is worth more than one that covers all of p4est. Wrap only what the task needs.
  Suggest further functions, arguments and checks, do not add them on the way.
- p4est4py stands on its own. Take names and patterns from the headers and examples of p4est, not from other libraries.
- Prefer the solution with less code, fewer files and fewer tools. Remove what a change makes superfluous.
- These were left out on purpose: a class for a single quadrant, `maxlevel` of `refine`, `is_balanced`, `mpirank` and `mpisize`
  (`mpicomm` has them), checks that all processes pass the same arguments, checks of the mesh in `Connectivity`.

## Interface

- The compiled modules `p4est4py.p4est` and `p4est4py.p8est` are the public interface. Do not wrap them in Python classes.
- `p4est4py.plot` is the only module that needs PyVista.
- Never call Python from inside of p4est. Take an array with one value for each local quadrant, or a function that computes it from
  the `Quadrants`. Return what users need to update their own data: an array of indices or a `Transfer`.
- An array argument with a fixed `dtype` or order gets `.noconvert()`, so values never change and nothing is copied without a
  message.
- Arguments with a default value need their keyword (`nb::kw_only()`).
- Raise an exception if a size or a value is wrong, before p4est aborts or computes nonsense.
- A check of the input must be cheap compared with the function. An expensive one is an `assert`, as in p4est, for example
  `p4est_is_balanced` in `Lnodes`.
- Docstrings are short and do not repeat the signature, which is in the stubs. They contain "Collective." if all processes have
  to call the function.

## C++

- Each source is compiled for 2D and for 3D. Write the 2D names. `#ifdef P4_TO_P8` is only for what differs in 3D, such as edges.
- An object of p4est is owned by a smart pointer with the destroy function of p4est as its deleter. Use an alias, as for
  `Connectivity`, and a struct only for a class with more members, as for `Forest`.
- Do not include `nanobind/stl/unique_ptr.h`, nor `nanobind/stl/shared_ptr.h` in a file that uses `Connectivity` in a binding. Their
  type casters would replace the bound class.
- For an argument of several types, bind overloads instead of a `std::variant`.
- Write `nb::`, not `nanobind::`. Write out the type of an array argument instead of an alias, `Flags` is the exception.
- Write out a few assignments instead of a loop over a table.
- A name says what the function does: `check_mpi4py`, not `init_mpi4py`.
- Comment only what would surprise a reader. For a workaround, name the defect and the version of p4est.

## Tests

- Tests pass serially and on any number of processes.
- The fixture `pxest` runs a test for 2D and for 3D.
- Each `assert` checks one thing, without tuples or `and`.
- Compare with an independent computation, for example a search among all quadrants. Do not keep lists of names or of files by hand.
- A value that must be rejected because it is too large has to be rejected on any number of processes. Otherwise the test fills the
  memory of the machine.
- `test/test_demos.py` runs each `demo/demo_*.py`.

## Documentation

- Write short, plain sentences in American English.
- Each demo has a page in `doc/demos/`, each module one in `doc/api/`. Add new pages to `doc/demos.md` or `doc/api.md`.
- The API pages come from the stubs, and nanobind generates these. Write a signature by hand (`nb::sig`) only if the generated
  one is wrong.
- A new source file belongs in `CMakeLists.txt` and in the table of `doc/design.md`.

## CI

- The configuration of a tool is in `pyproject.toml` if the tool supports it, so its command in `.github/workflows/ci.yml` stays short.
- Steps are written inline and shared by YAML anchors. No scripts, no composite actions, no linters for the workflow itself.
- Python tools come from the dependency group of their job. Actions are pinned by their hash, with the version in a comment.
- A new job belongs in `needs` of `status-check`.
- The matrix and the names of the jobs have the order p4est, compiler, MPI, Python, operating system.
- The version of p4est is also in `.devcontainer/Dockerfile`, `doc/installation.md` and `spack/`.

## Releases

- A tag `v1.2.3` publishes the source distribution to PyPI, once all jobs have passed. It has to be the `version` in `pyproject.toml`.
- There are no wheels. p4est gives each release a new version of its shared library, so a wheel would have to contain p4est, and
  would then only work with the MPI library that it was built with.
- PyPI shows the README, so its links and images are absolute.

## Commands

[doc/installation.md](doc/installation.md) explains how to install p4est. Install p4est4py again after each change, also of a Python
file: the tests and mypy use the installed package, pyrefly the stubs in `build/`.

```shell
pip install --group format --group lint --group test ".[plot]"

pytest
mpiexec -n 2 python -m mpi4py -m pytest

mypy
pyrefly coverage check --strict

ruff format
ruff check
git ls-files "*.cpp" "*.h" | xargs clang-format -i
gersemi -i CMakeLists.txt
typos
```

The jobs `format` and `lint` also run Prettier and clang-tidy, see [ci.yml](.github/workflows/ci.yml). Always run the tests on several
processes, and without environment variables that the documentation does not mention. Without PyVista, the demos and the tests of
the plots are skipped.

## Commits and pull requests

- One topic for each pull request. Move everything else to another one, so that each can be reviewed and merged on its own.
- One commit for each pull request, with a title like "Add Ghost" and no body. Rebase onto `main`, do not merge it.
- Open pull requests as drafts. The description is a short list of technical facts.
- Do not name a tool or a model as author: no `Co-Authored-By` trailer, no "Generated with" line.
- Only a maintainer merges.
