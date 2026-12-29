# p4est4py

Parallel adaptive quadtrees and octrees in Python, based on [p4est](https://www.p4est.org).

A forest is a coarse mesh of quadrilaterals or hexahedra, each of which is divided recursively into quadrants. Your data are
NumPy arrays with one row for each local quadrant, ghost or node.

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

# Values of the neighbors on other processes
ghost = p4est.Ghost(forest, p4est.CONNECT_FULL)
u_ghost = ghost.exchange_data(u)

# Nodes of linear finite elements
lnodes = p4est.Lnodes(forest, ghost, 1)
```

Run it with `mpiexec -n 3 python -m mpi4py program.py`.

```{toctree}
:maxdepth: 2

installation
demos
api
design
```
