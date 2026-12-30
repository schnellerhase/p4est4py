#include "array.h"
#include "bindings.h"
#include <nanobind/stl/shared_ptr.h>

using namespace nb::literals;
using namespace p4est4py;

namespace {
Ghost
new_ghost(std::shared_ptr<const Forest> forest, p4est_connect_type_t btype)
{
  p4est_t* p = forest->ptr.get();
  return { std::move(forest),
           { p4est_ghost_new(p, btype), p4est_ghost_destroy },
           p->revision };
}

Quadrants
ghosts(const Ghost& self)
{
  const sc_array_t& ghosts = self.ptr->ghosts;
  const auto* first = reinterpret_cast<const p4est_quadrant_t*>(ghosts.array);
  return { self.forest->connectivity, { first, first + ghosts.elem_count } };
}

nb::ndarray<nb::numpy>
exchange_data(const Ghost& self,
              const nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& data)
{
  p4est_t* p = self.forest->ptr.get();
  p4est_ghost_t* ghost = self.ptr.get();
  if (p->revision != self.revision)
    throw std::runtime_error("The forest has changed since the ghost layer "
                             "was created");
  const std::size_t data_size = row_size(data, p->local_num_quadrants);
  auto* rows = static_cast<std::byte*>(const_cast<void*>(data.data()));
  std::vector<void*> mirror_data(ghost->mirrors.elem_count);
  for (std::size_t i = 0; i < mirror_data.size(); ++i) {
    const auto* q = p4est_quadrant_array_index(&ghost->mirrors, i);
    mirror_data[i] = rows + data_size * q->p.piggy3.local_num;
  }
  auto ghost_data = new_rows(data, ghost->ghosts.elem_count);
  p4est_ghost_exchange_custom(
    p, ghost, data_size, mirror_data.data(), ghost_data.data());
  return ghost_data;
}
} // namespace

void
p4est4py::declare_ghost(nb::module_& m)
{
  nb::class_<Ghost>(
    m, "Ghost", "Quadrants of other processes next to the local ones.")
    .def(nb::new_(&new_ghost),
         "forest"_a,
         "btype"_a,
         "Create the ghost layer of a forest. Collective.")
    .def("exchange_data",
         &exchange_data,
         "data"_a.noconvert(),
         nb::sig(
           "def exchange_data(self, data: numpy.typing.NDArray[typing.Any]) -> "
           "numpy.typing.NDArray[typing.Any]"),
         "Get the rows of the ghosts from their owners. Collective.\n\n"
         "The array has one row for each local quadrant and must be "
         "C-contiguous, the result has one row for each ghost.")
    .def_prop_ro(
      "btype",
      [](const Ghost& self) { return self.ptr->btype; },
      "Which quadrants are neighbors.")
    .def_prop_ro("ghosts",
                 &ghosts,
                 "Copy of the ghosts, ordered by the processes that own them.")
    .def_prop_ro(
      "proc_offsets",
      [](const Ghost& self) {
        return nb::ndarray<nb::numpy, const p4est_locidx_t, nb::ndim<1>>(
          self.ptr->proc_offsets,
          { static_cast<std::size_t>(self.ptr->mpisize) + 1 });
      },
      "First ghost of each process, then the number of ghosts.");
}
