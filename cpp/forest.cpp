#include "array.h"
#include "bindings.h"
#include <algorithm>
#include <nanobind/stl/optional.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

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

using Flags = nb::ndarray<const bool, nb::ndim<1>, nb::device::cpu>;
using FlagsFunction = nb::typed<nb::callable, Flags(Quadrants)>;

Flags
evaluate(const Forest& self, const FlagsFunction& function)
{
  Flags flags;
  if (!nb::try_cast(function(quadrants(self)), flags, false))
    throw nb::type_error("The function must return an array of bool");
  return flags;
}

void
check_size(const Forest& self, const Flags& flags)
{
  if (flags.shape(0) != std::size_t(self.ptr->local_num_quadrants))
    throw std::invalid_argument("There must be one flag for each quadrant");
}

/// Without user data p4est does not use p.user_long. So each quadrant stores
/// its index there, and new ones inherit it from the quadrant they replace.
void
store_index(p4est_t* p)
{
  for_each_quadrant(p, [](auto, p4est_quadrant_t& quadrant, auto i) {
    quadrant.p.user_long = i;
  });
}

void
inherit_index(p4est_t*,
              p4est_topidx_t,
              int,
              p4est_quadrant_t* outgoing[],
              int num_incoming,
              p4est_quadrant_t* incoming[])
{
  for (int i = 0; i < num_incoming; ++i)
    incoming[i]->p.user_long = outgoing[0]->p.user_long;
}

std::vector<p4est_locidx_t>
stored_index(p4est_t* p)
{
  std::vector<p4est_locidx_t> result;
  // coarsen appends a value, which must not move the others
  result.reserve(std::size_t(p->local_num_quadrants) + 1);
  result.resize(p->local_num_quadrants);
  for_each_quadrant(
    p, [&result](auto, const p4est_quadrant_t& quadrant, auto i) {
      result[i] = static_cast<p4est_locidx_t>(quadrant.p.user_long);
    });
  return result;
}

std::vector<p4est_locidx_t>
refine(Forest& self, Flags flags)
{
  check_size(self, flags);
  p4est_t* p = self.ptr.get();
  store_index(p);
  p->user_pointer = &flags;
  p4est_refine_ext(
    p,
    0,
    P4EST_QMAXLEVEL,
    [](p4est_t* p, p4est_topidx_t, p4est_quadrant_t* q) -> int {
      return (*static_cast<const Flags*>(p->user_pointer))(q->p.user_long);
    },
    nullptr,
    inherit_index);
  return stored_index(p);
}

std::vector<p4est_locidx_t>
refine(Forest& self, const FlagsFunction& flags, bool recursive)
{
  p4est_gloidx_t before = self.ptr->global_num_quadrants;
  std::vector<p4est_locidx_t> result = refine(self, evaluate(self, flags));
  while (recursive and self.ptr->global_num_quadrants > before) {
    before = self.ptr->global_num_quadrants;
    std::vector<p4est_locidx_t> index = refine(self, evaluate(self, flags));
    for (p4est_locidx_t& i : index)
      i = result.at(i);
    result = std::move(index);
  }
  return result;
}

auto
coarsen(Forest& self, Flags flags)
{
  check_size(self, flags);
  p4est_t* p = self.ptr.get();
  const p4est_locidx_t old_num_quadrants = p->local_num_quadrants;
  store_index(p);
  p->user_pointer = &flags;
  p4est_coarsen_ext(
    p,
    0,
    0,
    [](p4est_t* p, p4est_topidx_t, p4est_quadrant_t* children[]) -> int {
      const auto& flags = *static_cast<const Flags*>(p->user_pointer);
      return std::all_of(
        children, children + P4EST_CHILDREN, [&](const p4est_quadrant_t* q) {
          return flags(q->p.user_long);
        });
    },
    nullptr,
    inherit_index);
  std::vector<p4est_locidx_t> first = stored_index(p);
  first.push_back(old_num_quadrants);
  return to_numpy(std::move(first));
}

auto
balance(Forest& self, p4est_connect_type_t btype)
{
  p4est_t* p = self.ptr.get();
  store_index(p);
#ifdef P4_TO_P8
  // p8est 2.8.8 misses neighbors at an edge that are four or more levels apart
  if (btype == P8EST_CONNECT_EDGE)
    p8est_balance_ext(p, P8EST_CONNECT_FACE, nullptr, inherit_index);
#endif
  p4est_balance_ext(p, btype, nullptr, inherit_index);
  return to_numpy(stored_index(p));
}

/// Change of the partition, from src_gfq to dest_gfq
struct Transfer
{
  std::vector<p4est_gloidx_t> dest_gfq;
  std::vector<p4est_gloidx_t> src_gfq;
  Comm mpicomm;
};

Transfer
partition(
  Forest& self,
  std::optional<nb::ndarray<const int, nb::ndim<1>, nb::device::cpu>> weights,
  bool allow_for_coarsening)
{
  p4est_t* p = self.ptr.get();
  const auto gfq = [p] {
    return std::vector(p->global_first_quadrant,
                       p->global_first_quadrant + p->mpisize + 1);
  };
  std::vector<p4est_gloidx_t> src_gfq = gfq();
  p4est_weight_t weight_fn = nullptr;
  if (weights) {
    if (weights->shape(0) != std::size_t(p->local_num_quadrants))
      throw std::invalid_argument("There must be one weight for each quadrant");
    for (std::size_t i = 0; i < weights->shape(0); ++i)
      if ((*weights)(i) < 0)
        throw std::invalid_argument("The weights must not be negative");
    store_index(p);
    p->user_pointer = &*weights;
    weight_fn = [](p4est_t* p, p4est_topidx_t, p4est_quadrant_t* q) -> int {
      return (*static_cast<decltype(&*weights)>(p->user_pointer))(
        q->p.user_long);
    };
  }
  p4est_partition_ext(p, allow_for_coarsening, weight_fn);
  return { gfq(), std::move(src_gfq), { p->mpicomm } };
}

nb::ndarray<nb::numpy>
transfer_fixed(
  const Transfer& self,
  const nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& src_data)
{
  int rank = 0;
  MPI_Comm_rank(self.mpicomm.comm, &rank);
  const auto num_rows = [rank](const std::vector<p4est_gloidx_t>& gfq) {
    return static_cast<std::size_t>(gfq[rank + 1] - gfq[rank]);
  };
  const std::size_t data_size = row_size(src_data, num_rows(self.src_gfq));
  auto dest_data = new_rows(src_data, num_rows(self.dest_gfq));
  p4est_transfer_fixed(self.dest_gfq.data(),
                       self.src_gfq.data(),
                       self.mpicomm.comm,
                       P4EST_COMM_TAG_LAST, // the first one free for users
                       dest_data.data(),
                       src_data.data(),
                       data_size);
  return dest_data;
}

unsigned
checksum(const Forest& self)
{
  if (!p4est_have_zlib())
    throw std::runtime_error("p4est is built without zlib");
  return p4est_checksum(self.ptr.get());
}

/// The steps of p4est_vtk_write_file, which aborts if it cannot write a file
void
write_vtk(const Forest& self, const char* filename)
{
  p4est_vtk_context_t* cont = p4est_vtk_context_new(self.ptr.get(), filename);
  cont = p4est_vtk_write_header(cont);
  if (cont != nullptr)
    cont = p4est_vtk_write_cell_dataf(cont, 1, 1, 1, 0, 0, 0, cont);
  if (cont == nullptr or p4est_vtk_write_footer(cont) != 0)
    throw std::runtime_error("The VTK files could not be written");
}
} // namespace

void
p4est4py::declare_forest(nb::module_& m)
{
  nb::class_<Transfer>(
    m, "Transfer", "Change of a partition, see :meth:`Forest.partition`.")
    .def(
      "fixed",
      &transfer_fixed,
      "src_data"_a.noconvert(),
      nb::sig("def fixed(self, src_data: numpy.typing.NDArray[typing.Any]) -> "
              "numpy.typing.NDArray[typing.Any]"),
      "Send the rows of an array, one for each local quadrant before the "
      "change, to the new owners of the quadrants. Collective.\n\n"
      "The array must be C-contiguous.");

  nb::class_<Forest>(m, "Forest", "Distributed forest of quadtrees or octrees.")
    .def(nb::new_(&new_forest),
         "mpicomm"_a,
         "connectivity"_a,
         nb::kw_only(),
         "min_level"_a = 0,
         "Create a uniform forest. Collective. The communicator is not "
         "duplicated.")
    .def(
      "refine",
      [](Forest& self, const Flags& flags) {
        return to_numpy(refine(self, flags));
      },
      "flags"_a.noconvert(),
      "Divide the quadrants with a flag. Collective.\n\n"
      "The array has one value for each local quadrant. The result is the "
      "index of the old quadrant that contains each new one.")
    .def(
      "refine",
      [](Forest& self, const FlagsFunction& flags, bool recursive) {
        return to_numpy(refine(self, flags, recursive));
      },
      "flags"_a,
      nb::kw_only(),
      "recursive"_a = false,
      "The same with a function that computes the array. If ``recursive``, "
      "this is repeated until no quadrant has a flag.")
    .def("coarsen",
         &coarsen,
         "flags"_a.noconvert(),
         "Replace quadrants by their parent if all of its children have a "
         "flag and are on the same process. Collective.\n\n"
         "The flags are those of :meth:`refine`. With the result ``first``, "
         "the new quadrant ``i`` replaces the old ones "
         "``first[i]:first[i + 1]``.")
    .def(
      "coarsen",
      [](Forest& self, const FlagsFunction& flags) {
        return coarsen(self, evaluate(self, flags));
      },
      "flags"_a,
      "The same with a function that computes the array.")
    .def("balance",
         &balance,
         "btype"_a,
         "Divide quadrants until the levels of neighbors differ by at most "
         "one. Collective.\n\n"
         "The result is the index of the old quadrant that contains each new "
         "one.")
    .def("partition",
         &partition,
         nb::kw_only(),
         "weights"_a.noconvert() = nb::none(),
         "allow_for_coarsening"_a = true,
         "Distribute the quadrants evenly over the processes. Collective.\n\n"
         "The weights are one int32 for each local quadrant, by default all "
         "are equal. With ``allow_for_coarsening`` the children of a quadrant "
         "stay on one process. The result sends data to the new owners.")
    .def(
      "is_valid",
      [](const Forest& self) { return p4est_is_valid(self.ptr.get()) != 0; },
      "Check the consistency of the forest. Collective.")
    .def("checksum",
         &checksum,
         "Checksum that does not depend on the partition. Collective.")
    .def("write_vtk",
         &write_vtk,
         "filename"_a,
         "Write the quadrants with their tree, level and process to VTK "
         "files. Collective.\n\n"
         "Each process writes ``filename_0000.vtu`` with its number, the "
         "first one also ``filename.pvtu`` and ``filename.visit`` for all of "
         "them. The quadrants are drawn at 0.95 of their size.")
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
