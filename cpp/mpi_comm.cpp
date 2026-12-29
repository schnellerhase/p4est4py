#include "mpi_comm.h"

// Only the communicators of the mpi4py C API. The full header compares the
// sizes of all types, and would fail for an mpi4py with another MPI library
// before check_mpi4py can explain it.
#define MPI4PY_LIMITED_API 1
#define MPI4PY_LIMITED_API_SKIP_DATATYPE 1
#define MPI4PY_LIMITED_API_SKIP_STATUS 1
#define MPI4PY_LIMITED_API_SKIP_REQUEST 1
#define MPI4PY_LIMITED_API_SKIP_MESSAGE 1
#define MPI4PY_LIMITED_API_SKIP_OP 1
#define MPI4PY_LIMITED_API_SKIP_GROUP 1
#define MPI4PY_LIMITED_API_SKIP_INFO 1
#define MPI4PY_LIMITED_API_SKIP_ERRHANDLER 1
#define MPI4PY_LIMITED_API_SKIP_SESSION 1
#define MPI4PY_LIMITED_API_SKIP_WIN 1
#define MPI4PY_LIMITED_API_SKIP_FILE 1
#include <mpi4py/mpi4py.h>

#include <stdexcept>
#include <string>

namespace nb = nanobind;

namespace p4est4py {
void
check_mpi4py()
{
  if (import_mpi4py() != 0)
    throw nb::python_error();

  // The import of mpi4py.MPI has initialized MPI, unless mpi4py.rc says
  // otherwise. If we see another state, we are linked to another library.
  nb::module_ mpi = nb::module_::import_("mpi4py.MPI");
  int initialized = 0;
  MPI_Initialized(&initialized);
  char version[MPI_MAX_LIBRARY_VERSION_STRING] = {};
  int len = 0;
  MPI_Get_library_version(version, &len);

  auto line = [](const std::string& s) { return s.substr(0, s.find('\n')); };
  const std::string ours = line(version);
  const std::string theirs =
    line(nb::str(mpi.attr("Get_library_version")()).c_str());
  if (ours != theirs or
      (initialized != 0) != nb::cast<bool>(mpi.attr("Is_initialized")())) {
    throw std::runtime_error(
      "p4est and mpi4py use different MPI libraries:\n  p4est:  " + ours +
      "\n  mpi4py: " + theirs +
      "\nInstall mpi4py from source with the MPI library of p4est, or "
      "select it with the environment variable MPI4PY_LIBMPI.");
  }
}

MPI_Comm*
get_comm(nb::handle object) noexcept
{
  return PyObject_TypeCheck(object.ptr(), &PyMPIComm_Type)
           ? PyMPIComm_Get(object.ptr())
           : nullptr;
}

nb::handle
new_comm(MPI_Comm comm) noexcept
{
  return PyMPIComm_New(comm);
}
} // namespace p4est4py
