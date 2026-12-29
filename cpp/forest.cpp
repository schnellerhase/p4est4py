#include "bindings.h"
#include <nanobind/ndarray.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace nb = nanobind;
using namespace nb::literals;
using namespace p4est4py;

namespace {
Forest
new_forest(Comm mpicomm, Connectivity connectivity, int min_level)
{
  if (mpicomm.comm == MPI_COMM_NULL)
    throw std::invalid_argument("The communicator is MPI.COMM_NULL");
  // p4est counts the quadrants of a tree with 32 bits
  constexpr int max_level = 30 / P4EST_DIM;
  if (min_level < 0 or min_level > max_level)
    throw std::invalid_argument("min_level must be between 0 and " +
                                std::to_string(max_level));
  p4est_t* p = p4est_new_ext(
    mpicomm.comm, connectivity.get(), 0, min_level, 1, 0, nullptr, nullptr);
  return { std::move(connectivity), { p, p4est_destroy } };
}

/// Call f(tree, quadrant, index) for the local quadrants in order
template<typename F>
void
for_each_quadrant(p4est_t* p, F f)
{
  p4est_locidx_t i = 0;
  for (auto t = p->first_local_tree; t <= p->last_local_tree; ++t) {
    sc_array_t* quadrants = &p4est_tree_array_index(p->trees, t)->quadrants;
    for (std::size_t j = 0; j < quadrants->elem_count; ++j, ++i)
      f(t, *p4est_quadrant_array_index(quadrants, j), i);
  }
}

Quadrants
quadrants(const Forest& self)
{
  std::vector<p4est_quadrant_t> result(self.ptr->local_num_quadrants);
  for_each_quadrant(
    self.ptr.get(),
    [&result](auto tree, const p4est_quadrant_t& quadrant, auto i) {
      result[i] = quadrant;
      result[i].p.piggy3.which_tree = tree;
      result[i].p.piggy3.local_num = i;
    });
  return { self.connectivity, std::move(result) };
}

unsigned
checksum(const Forest& self)
{
  if (!p4est_have_zlib())
    throw std::runtime_error("p4est is built without zlib");
  return p4est_checksum(self.ptr.get());
}
} // namespace

void
p4est4py::declare_forest(nb::module_& m)
{
  nb::class_<Forest>(m, "Forest", "Distributed forest of quadtrees or octrees.")
    .def(nb::new_(&new_forest),
         "mpicomm"_a,
         "connectivity"_a,
         nb::kw_only(),
         "min_level"_a = 0,
         "Create a uniform forest. Collective. The communicator is not "
         "duplicated.")
    .def(
      "is_valid",
      [](const Forest& self) { return p4est_is_valid(self.ptr.get()) != 0; },
      "Check the consistency of the forest. Collective.")
    .def("checksum",
         &checksum,
         "Checksum that does not depend on the partition. Collective.")
    .def_prop_ro(
      "mpicomm",
      [](const Forest& self) { return Comm{ self.ptr->mpicomm }; },
      "Communicator.")
    .def_ro("connectivity", &Forest::connectivity, "Coarse mesh.")
    .def_prop_ro(
      "local_num_quadrants",
      [](const Forest& self) { return self.ptr->local_num_quadrants; },
      "Number of quadrants of this process.")
    .def_prop_ro(
      "global_num_quadrants",
      [](const Forest& self) { return self.ptr->global_num_quadrants; },
      "Number of quadrants of all processes.")
    .def_prop_ro(
      "global_first_quadrant",
      [](const Forest& self) {
        return nb::ndarray<nb::numpy, p4est_gloidx_t, nb::ndim<1>>(
          self.ptr->global_first_quadrant,
          { static_cast<std::size_t>(self.ptr->mpisize) + 1 });
      },
      nb::rv_policy::copy,
      "Global index of the first quadrant of each process, then the global "
      "number of quadrants. A copy.")
    .def_prop_ro("quadrants", &quadrants, "Copy of the local quadrants.");
}
