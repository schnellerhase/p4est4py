#pragma once

#ifndef P4_TO_P8
#include <p4est_algorithms.h>
#include <p4est_bits.h>
#include <p4est_communication.h>
#include <p4est_extended.h>
#else
#include <p4est_to_p8est.h>
#include <p8est_algorithms.h>
#include <p8est_bits.h>
#include <p8est_communication.h>
#include <p8est_extended.h>
#endif

#include "mpi_comm.h"
#include <memory>
#include <nanobind/nanobind.h>
#include <vector>

namespace p4est4py {
using Connectivity = std::shared_ptr<p4est_connectivity_t>;

struct Forest
{
  Connectivity connectivity; // p4est_destroy reads it
  std::unique_ptr<p4est_t, decltype(&p4est_destroy)> ptr;
};

/// Copies of quadrants, with their tree and their index in p.piggy3
struct Quadrants
{
  Connectivity connectivity;
  std::vector<p4est_quadrant_t> quadrants;
};

void
declare_connectivity(nb::module_& m);
void
declare_forest(nb::module_& m);
void
declare_quadrants(nb::module_& m);
} // namespace p4est4py
