# p4est4py

Parallel adaptive quadtrees and octrees in Python, based on [p4est](https://www.p4est.org).

```python
from mpi4py import MPI
import numpy as np
from p4est4py import p4est

connectivity = p4est.Connectivity.new_brick(2, 1)
forest = p4est.Forest(MPI.COMM_WORLD, connectivity, min_level=3)
u = forest.quadrants.midpoint()[:, 0]  # one value for each local quadrant

# Refine around a point, u follows the forest
u = u[forest.refine(lambda q: np.linalg.norm(q.midpoint() - [1, 0.5, 0], axis=1) < 0.2)]
u = u[forest.balance(p4est.CONNECT_FULL)]
u = forest.partition().fixed(u)
```

Run it with `mpiexec -n 3 python -m mpi4py program.py`.

## Installation

p4est 2.8.7 or later (built by CMake, with MPI), a compiler for C++20 and CMake are required.

```shell
pip install ".[plot]"
```

[doc/installation.md](doc/installation.md) has more details.

## Documentation

- [demo/](demo) contains programs to start with.
- [doc/design.md](doc/design.md) explains how the bindings are built.
- [doc/installation.md](doc/installation.md#documentation) shows how to build the pages with the API.

## License

GNU General Public License, version 2 or later, as p4est.
