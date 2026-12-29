#include "array.h"
#include "bindings.h"
#include <algorithm>
#include <cstdint>

using namespace nb::literals;
using namespace p4est4py;

namespace {
/// Getter of a member. The level is an int8 in p4est, with which NumPy would
/// overflow in `1 << level`.
template<typename F>
auto
member(F get)
{
  return [get](const Quadrants& self) {
    std::vector<std::int32_t> values(self.quadrants.size());
    std::ranges::transform(self.quadrants, values.begin(), get);
    return to_numpy(std::move(values));
  };
}

/// Coordinates of num_points points of each quadrant in the space of the
/// vertices. point(q, i, coords) computes point i of a quadrant in its tree.
template<typename F>
std::vector<double>
to_vertex(const Quadrants& self, int num_points, F point)
{
  std::vector<double> result(self.quadrants.size() * num_points * 3);
  double* vxyz = result.data();
  for (const p4est_quadrant_t& q : self.quadrants)
    for (int i = 0; i < num_points; ++i, vxyz += 3) {
      p4est_qcoord_t coords[P4EST_DIM];
      point(&q, i, coords);
      p4est_qcoord_to_vertex(self.connectivity.get(),
                             q.p.piggy3.which_tree,
                             coords[0],
                             coords[1],
#ifdef P4_TO_P8
                             coords[2],
#endif
                             vxyz);
    }
  return result;
}

Quadrants
parent(const Quadrants& self)
{
  Quadrants result = self;
  for (p4est_quadrant_t& q : result.quadrants)
    if (q.level > 0)
      p4est_quadrant_parent(&q, &q);
  return result;
}

auto
midpoint(const Quadrants& self)
{
  return to_numpy<3>(to_vertex(
    self, 1, [](const p4est_quadrant_t* q, int, p4est_qcoord_t* coords) {
      p4est_quadrant_volume_coordinates(q, coords);
    }));
}

auto
corners(const Quadrants& self)
{
  return to_numpy<P4EST_CHILDREN, 3>(
    to_vertex(self, P4EST_CHILDREN, p4est_quadrant_corner_coordinates));
}
} // namespace

void
p4est4py::declare_quadrants(nb::module_& m)
{
  constexpr auto policy = nb::rv_policy::automatic; // they are new arrays
  nb::class_<Quadrants>(
    m, "Quadrants", "Quadrants, with one array for each of their members.")
    .def("__len__", [](const Quadrants& self) { return self.quadrants.size(); })
    .def("parent",
         &parent,
         "Parent of each quadrant, those of level 0 stay as they are.")
    .def("midpoint",
         &midpoint,
         "Midpoints in the space of the vertices of the connectivity.")
    .def("corners",
         &corners,
         "Corners in z-order, in the space of the vertices of the "
         "connectivity.")
    .def_prop_ro("x",
                 member(&p4est_quadrant_t::x),
                 policy,
                 "Coordinate x of the lower corner, less than ``ROOT_LEN``.")
    .def_prop_ro("y",
                 member(&p4est_quadrant_t::y),
                 policy,
                 "Coordinate y of the lower corner, less than ``ROOT_LEN``.")
#ifdef P4_TO_P8
    .def_prop_ro("z",
                 member(&p4est_quadrant_t::z),
                 policy,
                 "Coordinate z of the lower corner, less than ``ROOT_LEN``.")
#endif
    .def_prop_ro("level",
                 member(&p4est_quadrant_t::level),
                 policy,
                 "Refinement level, the side length is ``ROOT_LEN >> level``.")
    .def_prop_ro(
      "which_tree",
      member([](const p4est_quadrant_t& q) { return q.p.piggy3.which_tree; }),
      policy,
      "Tree of the quadrant.")
    .def_prop_ro(
      "local_num",
      member([](const p4est_quadrant_t& q) { return q.p.piggy3.local_num; }),
      policy,
      "Index among the quadrants of the process that owns it.");
}
