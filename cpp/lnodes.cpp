#include "bindings.h"
#include <cstddef>
#include <nanobind/ndarray.h>
#include <stdexcept>
#include <string>

using namespace nb::literals;
using namespace p4est4py;

namespace {
using Lnodes = std::unique_ptr<p4est_lnodes_t, decltype(&p4est_lnodes_destroy)>;

Lnodes
new_lnodes(const Forest& forest, const Ghost& ghost, int degree)
{
  p4est_t* p = forest.ptr.get();
  if (ghost.forest.get() != &forest or ghost.revision != p->revision)
    throw std::invalid_argument("The ghost layer is not that of the forest");
  if (ghost.ptr->btype != P4EST_CONNECT_FULL)
    throw std::invalid_argument("The ghost layer needs CONNECT_FULL");
  if (degree == 0 or degree < -P4EST_DIM)
    throw std::invalid_argument("degree must be positive or between -" +
                                std::to_string(P4EST_DIM) + " and -1");
  if (!p4est_is_balanced(
        p, degree == -1 ? P4EST_CONNECT_FACE : P4EST_CONNECT_ALMOST))
    throw std::invalid_argument("The forest is not balanced");
  return { p4est_lnodes_new(p, ghost.ptr.get(), degree), p4est_lnodes_destroy };
}

/// Read-only view, def_prop_ro makes it keep the nodes alive
template<typename T, typename... N>
auto
view(const T* data, N... shape)
{
  return nb::ndarray<nb::numpy, const T, nb::ndim<sizeof...(N)>>(
    data, { static_cast<std::size_t>(shape)... });
}
} // namespace

void
p4est4py::declare_lnodes(nb::module_& m)
{
  nb::class_<Lnodes>(m,
                     "Lnodes",
                     "Numbering of the nodes of continuous finite elements.\n\n"
                     "The local nodes are first those that this process owns, "
                     "then those of other processes.")
    .def(nb::new_(&new_lnodes),
         "forest"_a,
         "ghost"_a,
         "degree"_a,
         "Number the nodes of a balanced forest. Collective.\n\n"
         "The ghost layer needs ``CONNECT_FULL``. A positive degree leads to "
         "``(degree + 1)**DIM`` nodes for each quadrant. With the degree -1 "
         "the nodes are the faces, with -2 also the edges (3D) or corners "
         "(2D), with -3 also the corners (3D).")
    .def_prop_ro(
      "degree",
      [](const Lnodes& self) { return self->degree; },
      "Degree of the elements.")
    .def_prop_ro(
      "vnodes",
      [](const Lnodes& self) { return self->vnodes; },
      "Number of nodes of each quadrant.")
    .def_prop_ro(
      "num_local_elements",
      [](const Lnodes& self) { return self->num_local_elements; },
      "Number of local quadrants.")
    .def_prop_ro(
      "num_local_nodes",
      [](const Lnodes& self) { return self->num_local_nodes; },
      "Number of nodes of the local quadrants.")
    .def_prop_ro(
      "owned_count",
      [](const Lnodes& self) { return self->owned_count; },
      "Number of nodes that this process owns.")
    .def_prop_ro(
      "global_offset",
      [](const Lnodes& self) { return self->global_offset; },
      "Global index of the first node that this process owns.")
    .def_prop_ro(
      "global_owned_count",
      [](const Lnodes& self) {
        int size = 0;
        MPI_Comm_size(self->mpicomm, &size);
        return view(self->global_owned_count, size);
      },
      "Number of nodes that each process owns.")
    .def_prop_ro(
      "nonlocal_nodes",
      [](const Lnodes& self) {
        return view(self->nonlocal_nodes,
                    self->num_local_nodes - self->owned_count);
      },
      "Global index of each local node of other processes.")
    .def_prop_ro(
      "element_nodes",
      [](const Lnodes& self) {
        return view(
          self->element_nodes, self->num_local_elements, self->vnodes);
      },
      "Local nodes of each quadrant.\n\n"
      "For a positive degree they are in lexicographic order, where x varies "
      "fastest. For a negative degree first the faces, then the edges, then "
      "the corners.");
}
