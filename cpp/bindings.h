#pragma once

#ifndef P4_TO_P8
#include <p4est_extended.h>
#else
#include <p4est_to_p8est.h>
#include <p8est_extended.h>
#endif

#include "mpi_comm.h"
#include <memory>
#include <nanobind/nanobind.h>

namespace p4est4py {
using Connectivity =
  std::unique_ptr<p4est_connectivity_t, decltype(&p4est_connectivity_destroy)>;

void
declare_connectivity(nanobind::module_& m);
} // namespace p4est4py
