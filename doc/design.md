# Design

This page is for those who want to judge or extend the bindings. All classes are written in C++, only the plots in Python.

## Names

The names are those of the C library without its prefix. The struct `p4est_connectivity_t` is the class `Connectivity`, its
members are read-only properties, and `p4est_connectivity_new_brick` is the method `Connectivity.new_brick`. Only `p4est_t` has
another name, `Forest`. `Quadrants` is an array of `p4est_quadrant_t`, and `Transfer` holds the arguments that all functions
`p4est_transfer_…` have in common. A function whose name ends in `_new` is the constructor. Arguments with a default value,
such as `periodic_a`, need their keyword.

## 2D and 3D

The sources are compiled twice. They use the names for 2D, and for the second module `P4_TO_P8` is defined, so that the header
`p4est_to_p8est.h` replaces them by those for 3D. This is how p4est itself makes p8est. What exists only in 3D, for example edges,
is between `#ifdef P4_TO_P8` and `#endif`.

| File in `cpp/`               | Contents                               |
| ---------------------------- | -------------------------------------- |
| `array.h`                    | new NumPy arrays                       |
| `bindings.h`                 | the headers of p4est, for 2D or for 3D |
| `connectivity.cpp`           | the class `Connectivity`               |
| `forest.cpp`                 | the class `Forest`                     |
| `ghost.cpp`                  | the class `Ghost`                      |
| `lnodes.cpp`                 | the class `Lnodes`                     |
| `module.cpp`                 | the module and its constants           |
| `mpi_comm.h`, `mpi_comm.cpp` | communicators of mpi4py                |
| `quadrants.cpp`              | the class `Quadrants`                  |

## Memory

The arrays of a connectivity and of nodes are read-only views of the memory of p4est, without a copy. They keep the object
alive. What changes with a forest is copied, for example `global_first_quadrant` and the quadrants, so older copies stay as
they are.

A forest keeps its connectivity alive, and a ghost layer its forest. After a change of the forest the ghost layer is outdated,
then an exchange of data raises an exception.

## Arrays instead of callbacks

No Python code runs inside of p4est. Where p4est asks a callback about each quadrant, there is an array with one value for each
local quadrant, or a function that computes the array from the `Quadrants`. User data are arrays as well, not stored in the
forest, and the methods that change the forest return what is necessary to update them:

```python
u = u[forest.refine(flags)]
transfer = forest.partition()
u = transfer.fixed(u)
```

Flags, weights and other arguments of p4est are never converted to another `dtype`, because this could change their values
without a message. User data are never copied to another order either, they have to be C-contiguous.

## Collective functions

As in C, all processes have to call a collective function, with the same arguments. If one of them raises an exception, the
others wait for it. `python -m mpi4py` ends all processes in this case.

## Process-wide settings

The import changes one setting of the whole process, so it can affect other libraries: the log threshold of libsc is set to
errors, because p4est otherwise prints what it does to stdout. libsc sets the log file and the handler in the same call, they
get their default values. The leak warnings of nanobind are switched off only for p4est4py, except in a debug build.
