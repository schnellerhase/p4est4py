#pragma once

#include <cstdint>
#include <mpi.h>
#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace p4est4py {
/// Check that mpi4py uses the same MPI library, and import its C API
void
check_mpi4py();

/// Communicator of mpi4py. MPI_Comm itself is an int in MPICH.
struct Comm
{
  MPI_Comm comm;
};

/// Communicator of a Python object, nullptr if it is something else
MPI_Comm*
get_comm(nb::handle object) noexcept;

nb::handle
new_comm(MPI_Comm comm) noexcept;
} // namespace p4est4py

template<>
struct nb::detail::type_caster<p4est4py::Comm>
{
  NB_TYPE_CASTER(p4est4py::Comm, const_name("mpi4py.MPI.Comm"))

  bool from_python(handle src, std::uint32_t, cleanup_list*) noexcept
  {
    const MPI_Comm* comm = p4est4py::get_comm(src);
    if (comm != nullptr)
      value.comm = *comm;
    return comm != nullptr;
  }

  static handle from_cpp(p4est4py::Comm src, rv_policy, cleanup_list*) noexcept
  {
    return p4est4py::new_comm(src.comm);
  }
};
