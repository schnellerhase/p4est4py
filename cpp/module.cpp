#include "bindings.h"
#include <cstddef>
#include <cstdlib>
#include <nanobind/ndarray.h>

using namespace p4est4py;

namespace {
/// Read-only array that views a table of p4est
template<std::size_t m, std::size_t n>
nb::object
table(const int (&values)[m][n])
{
  return nb::cast(nb::ndarray<nb::numpy, const int>(values, { m, n }),
                  nb::rv_policy::reference);
}
} // namespace

#ifndef P4_TO_P8
NB_MODULE(p4est, m)
#else
NB_MODULE(p8est, m)
#endif
{
  m.doc() = "Python bindings of " P4EST_STRING
            ". The names are those of the C library without its prefix.";
#ifdef NDEBUG
  nb::set_leak_warnings(false);
#endif

  if (!std::getenv("NB_STUBGEN"))
    check_mpi4py();

  // By default p4est prints to stdout
  sc_set_log_defaults(nullptr, nullptr, SC_LP_ERROR);

  m.attr("DIM") = P4EST_DIM;
  m.attr("CHILDREN") = P4EST_CHILDREN;
  m.attr("HALF") = P4EST_HALF;
  m.attr("FACES") = P4EST_FACES;
  m.attr("MAXLEVEL") = P4EST_MAXLEVEL;
  m.attr("QMAXLEVEL") = P4EST_QMAXLEVEL;
  m.attr("ROOT_LEN") = P4EST_ROOT_LEN;
  m.attr("face_corners") = table(p4est_face_corners);
#ifdef P4_TO_P8
  m.attr("EDGES") = P8EST_EDGES;
  m.attr("edge_corners") = table(p8est_edge_corners);
#endif

  // No CONNECT_SELF: p4est_balance and p4est_ghost_new abort with it
  nb::enum_<p4est_connect_type_t> connect_type(
    m,
    "ConnectType",
    "Which quadrants are neighbors.\n\n"
    "CONNECT_FULL is CONNECT_CORNER. CONNECT_ALMOST is CONNECT_FACE, in 3D "
    "CONNECT_EDGE.");
  connect_type.value("CONNECT_FACE", P4EST_CONNECT_FACE, "Common face.");
#ifdef P4_TO_P8
  connect_type.value(
    "CONNECT_EDGE", P8EST_CONNECT_EDGE, "Common face or edge.");
#endif
  connect_type.value(
    "CONNECT_CORNER", P4EST_CONNECT_CORNER, "At least one common point.");
  connect_type.export_values();
  // value() would add these as members of their own, not equal to the others
  m.attr("CONNECT_ALMOST") = connect_type.attr("CONNECT_ALMOST") =
    nb::cast(P4EST_CONNECT_ALMOST);
  m.attr("CONNECT_FULL") = connect_type.attr("CONNECT_FULL") =
    nb::cast(P4EST_CONNECT_FULL);

  declare_connectivity(m);
  declare_quadrants(m);
  declare_forest(m);
  declare_ghost(m);
  declare_lnodes(m);

  m.def("version", &p4est_version, "Version of the p4est library in use.");
}
