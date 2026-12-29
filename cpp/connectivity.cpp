#include "bindings.h"
#include <cstddef>
#include <nanobind/ndarray.h>
#include <stdexcept>

namespace nb = nanobind;
using namespace nb::literals;
using namespace p4est4py;

namespace {
/// Read-only view of a table, def_prop_ro makes it keep the connectivity alive
template<typename T, std::size_t n>
auto
view(const T* table, p4est_topidx_t rows)
{
  return nb::ndarray<nb::numpy, const T, nb::shape<-1, n>>(
    table, { static_cast<std::size_t>(rows), n });
}

Connectivity
new_connectivity(
  const nb::ndarray<const double, nb::shape<-1, 3>, nb::device::cpu>& vertices,
  const nb::ndarray<const p4est_topidx_t,
                    nb::shape<-1, P4EST_CHILDREN>,
                    nb::device::cpu>& tree_to_vertex)
{
  const auto num_vertices = static_cast<p4est_topidx_t>(vertices.shape(0));
  const auto num_trees = static_cast<p4est_topidx_t>(tree_to_vertex.shape(0));
  if (num_trees == 0)
    throw std::invalid_argument("The number of trees must be positive");
  Connectivity self{
#ifndef P4_TO_P8
    p4est_connectivity_new(num_vertices, num_trees, 0, 0),
#else
    p8est_connectivity_new(num_vertices, num_trees, 0, 0, 0, 0),
#endif
    p4est_connectivity_destroy
  };
  for (p4est_topidx_t i = 0; i < num_vertices; ++i)
    for (int j = 0; j < 3; ++j)
      self->vertices[3 * i + j] = vertices(i, j);
  for (p4est_topidx_t tree = 0; tree < num_trees; ++tree) {
    for (int i = 0; i < P4EST_CHILDREN; ++i) {
      const p4est_topidx_t vertex = tree_to_vertex(tree, i);
      if (vertex < 0 or vertex >= num_vertices)
        throw std::invalid_argument("A tree has a vertex that does not exist");
      self->tree_to_vertex[P4EST_CHILDREN * tree + i] = vertex;
    }
    for (int i = 0; i < P4EST_FACES; ++i) {
      self->tree_to_tree[P4EST_FACES * tree + i] = tree;
      self->tree_to_face[P4EST_FACES * tree + i] = static_cast<int8_t>(i);
    }
  }
  p4est_connectivity_complete(self.get());
  return self;
}

#ifndef P4_TO_P8
Connectivity
new_brick(int m, int n, bool periodic_a, bool periodic_b)
{
  if (m < 1 or n < 1)
    throw std::invalid_argument("The number of trees must be positive");
  return { p4est_connectivity_new_brick(m, n, periodic_a, periodic_b),
           p4est_connectivity_destroy };
}
#else
Connectivity
new_brick(int m,
          int n,
          int p,
          bool periodic_a,
          bool periodic_b,
          bool periodic_c)
{
  if (m < 1 or n < 1 or p < 1)
    throw std::invalid_argument("The number of trees must be positive");
  return { p8est_connectivity_new_brick(
             m, n, p, periodic_a, periodic_b, periodic_c),
           p8est_connectivity_destroy };
}
#endif
} // namespace

void
p4est4py::declare_connectivity(nb::module_& m)
{
  nb::class_<Connectivity>(
    m, "Connectivity", "Coarse mesh, the roots of the trees.")
    .def(nb::new_(&new_connectivity),
         "vertices"_a.noconvert(),
         "tree_to_vertex"_a.noconvert(),
         "Connect trees that have the vertices of a face in common.\n\n"
         "The vertices of each tree are in z-order, where x varies fastest. "
         "In 3D all trees must have the same handedness.")
    .def_static(
      "new_brick",
      &new_brick,
      "m"_a,
      "n"_a,
#ifdef P4_TO_P8
      "p"_a,
#endif
      nb::kw_only(),
      "periodic_a"_a = false,
      "periodic_b"_a = false,
#ifdef P4_TO_P8
      "periodic_c"_a = false,
#endif
      "Rectangle or box of unit trees, numbered along a Morton curve.")
    .def(
      "is_valid",
      [](const Connectivity& self) {
        return p4est_connectivity_is_valid(self.get()) != 0;
      },
      "Check the consistency of all tables.")
    .def_prop_ro(
      "num_trees",
      [](const Connectivity& self) { return self->num_trees; },
      "Number of trees.")
    .def_prop_ro(
      "vertices",
      [](const Connectivity& self) {
        return view<double, 3>(self->vertices, self->num_vertices);
      },
      "Coordinates of the vertices.")
    .def_prop_ro(
      "tree_to_vertex",
      [](const Connectivity& self) {
        return view<p4est_topidx_t, P4EST_CHILDREN>(self->tree_to_vertex,
                                                    self->num_trees);
      },
      "Vertices of each tree in z-order.")
    .def_prop_ro(
      "tree_to_tree",
      [](const Connectivity& self) {
        return view<p4est_topidx_t, P4EST_FACES>(self->tree_to_tree,
                                                 self->num_trees);
      },
      "Neighbor of each tree across its faces, at a boundary the tree itself.")
    .def_prop_ro(
      "tree_to_face",
      [](const Connectivity& self) {
        return view<int8_t, P4EST_FACES>(self->tree_to_face, self->num_trees);
      },
      "Face of the neighbor, plus ``FACES`` times the orientation.");
}
