#pragma once

#include <mpi.h>
#include <nanobind/nanobind.h>

namespace p4est4py {
/// Check that mpi4py uses the same MPI library, and import its C API
void
check_mpi4py();
} // namespace p4est4py
