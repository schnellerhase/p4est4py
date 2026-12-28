#include "bindings.h"
#include <cstdlib>

using namespace p4est4py;

#ifndef P4_TO_P8
NB_MODULE(p4est, m)
#else
NB_MODULE(p8est, m)
#endif
{
  m.doc() = "Python bindings of " P4EST_STRING
            ". The names are those of the C library without its prefix.";
#ifdef NDEBUG
  nanobind::set_leak_warnings(false);
#endif

  if (!std::getenv("NB_STUBGEN"))
    check_mpi4py();

  // By default p4est prints to stdout
  sc_set_log_defaults(nullptr, nullptr, SC_LP_ERROR);

  m.def("version", &p4est_version, "Version of the p4est library in use.");
}
