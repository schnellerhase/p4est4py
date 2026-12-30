#include "array.h"
#include "bindings.h"
#include <cassert>
#include <cstddef>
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
  assert(p4est_is_balanced(
    p, degree == -1 ? P4EST_CONNECT_FACE : P4EST_CONNECT_ALMOST));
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

/// Table with n values for each quadrant, which decode(face_code, values) sets
template<int n, typename F>
auto
decoded(const Lnodes& self, F decode)
{
  // p4est_lnodes_decode sets no values if nothing is hanging
  std::vector<int> result(std::size_t(self->num_local_elements) * n, -1);
  for (p4est_locidx_t i = 0; i < self->num_local_elements; ++i)
    decode(self->face_code[i], &result[std::size_t(i) * n]);
  return to_numpy<n>(std::move(result));
}

#ifndef P4_TO_P8
auto
hanging_face(const Lnodes& self)
{
  return decoded<P4EST_FACES>(self, p4est_lnodes_decode);
}
#else
auto
hanging_face(const Lnodes& self)
{
  return decoded<P8EST_FACES>(self, [](p8est_lnodes_code_t code, int* faces) {
    int edges[P8EST_EDGES];
    p8est_lnodes_decode(code, faces, edges);
  });
}

auto
hanging_edge(const Lnodes& self)
{
  return decoded<P8EST_EDGES>(self, [](p8est_lnodes_code_t code, int* edges) {
    int faces[P8EST_FACES];
    p8est_lnodes_decode(code, faces, edges);
  });
}
#endif

sc_array_t
wrap(const Lnodes& self,
     const nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>&
       node_data)
{
  const auto n = static_cast<std::size_t>(self->num_local_nodes);
  if (node_data.shape(0) != n)
    throw std::invalid_argument("There must be one value for each local node");
  sc_array_t array;
  sc_array_init_data(&array, node_data.data(), sizeof(double), n);
  return array;
}

void
share_owned(
  const Lnodes& self,
  const nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>&
    node_data)
{
  sc_array_t array = wrap(self, node_data);
  p4est_lnodes_share_owned(&array, self.get());
}

void
share_sum(const Lnodes& self,
          const nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>&
            node_data)
{
  sc_array_t array = wrap(self, node_data);
  p4est_lnodes_buffer_t* buffer = p4est_lnodes_share_all(&array, self.get());
  for (std::size_t i = 0; i < self->sharers->elem_count; ++i) {
    // The values of this process itself are not in the buffer
    auto* received =
      static_cast<sc_array_t*>(sc_array_index(buffer->recv_buffers, i));
    auto* nodes =
      &p4est_lnodes_rank_array_index(self->sharers, i)->shared_nodes;
    for (std::size_t j = 0; j < received->elem_count; ++j) {
      const auto node = *static_cast<p4est_locidx_t*>(sc_array_index(nodes, j));
      node_data(node) += *static_cast<double*>(sc_array_index(received, j));
    }
  }
  p4est_lnodes_buffer_destroy(buffer);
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
         "The forest has to be balanced with ``CONNECT_ALMOST``, for the "
         "degree -1 with ``CONNECT_FACE``, or the nodes are wrong. Only a "
         "debug build checks this. "
         "The ghost layer needs ``CONNECT_FULL``. A positive degree leads to "
         "``(degree + 1)**DIM`` nodes for each quadrant. With the degree -1 "
         "the nodes are the faces, with -2 also the edges (3D) or corners "
         "(2D), with -3 also the corners (3D).")
    .def("hanging_face",
         &hanging_face,
         "Which part of the face of a larger neighbor each face is, in "
         "z-order, and -1 if it is not hanging.")
#ifdef P4_TO_P8
    .def("hanging_edge",
         &hanging_edge,
         "Which edges are hanging.\n\n"
         "-1: not hanging, 0 or 1: first or second half of a larger edge, 2 or "
         "3: the same, and the edge also belongs to a hanging face, 4: inside "
         "of a larger face. Not valid for the degree -1.")
#endif
    .def("share_owned",
         &share_owned,
         "node_data"_a.noconvert(),
         "Overwrite the values of nodes of other processes with those of the "
         "owners. Collective.\n\n"
         "The array has one value for each local node.")
    .def("share_sum",
         &share_sum,
         "node_data"_a.noconvert(),
         "Add the values of the other processes for each node. Collective.\n\n"
         "The array has one value for each local node.")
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
      "the corners. On a hanging face or edge they are the nodes of the "
      "larger one, so a node at a hanging corner is at the same corner of "
      "the :meth:`Quadrants.parent`.")
    .def_prop_ro(
      "face_code",
      [](const Lnodes& self) {
        return view(self->face_code, self->num_local_elements);
      },
      "0 for each quadrant without hanging faces and edges.");
}
