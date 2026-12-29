cmake_minimum_required(VERSION 3.26...4.4)
project(p4est4py LANGUAGES C CXX)

set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
  COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir
  OUTPUT_VARIABLE nanobind_ROOT
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY
)
execute_process(
  COMMAND ${Python_EXECUTABLE} -c "import mpi4py; print(mpi4py.get_include())"
  OUTPUT_VARIABLE MPI4PY_INCLUDE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY
)
find_package(nanobind REQUIRED CONFIG)
find_package(P4EST 2.8.7 REQUIRED CONFIG)
if(NOT P4EST_ENABLE_MPI OR NOT P4EST_ENABLE_P8EST)
  message(FATAL_ERROR "${P4EST_DIR}: p4est is built without MPI or p8est")
endif()

foreach(module IN ITEMS p4est p8est)
  set(target p4est4py_${module})
  nanobind_add_module(
    ${target}
    NB_DOMAIN ${target}
    NB_SUPPRESS_WARNINGS
    NOMINSIZE
    cpp/connectivity.cpp
    cpp/forest.cpp
    cpp/ghost.cpp
    cpp/lnodes.cpp
    cpp/module.cpp
    cpp/mpi_comm.cpp
    cpp/quadrants.cpp
  )
  target_compile_features(${target} PRIVATE cxx_std_20)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  if(module STREQUAL "p8est")
    target_compile_definitions(${target} PRIVATE P4_TO_P8=) # as in p4est_to_p8est.h
  endif()
  target_include_directories(${target} SYSTEM PRIVATE ${MPI4PY_INCLUDE_DIR})
  target_link_libraries(${target} PRIVATE P4EST::P4EST)
  set_target_properties(
    ${target}
    PROPERTIES OUTPUT_NAME ${module} INSTALL_RPATH_USE_LINK_PATH ON
  )
  install(TARGETS ${target} LIBRARY DESTINATION p4est4py)

  nanobind_add_stub(
    ${target}_stub
    MODULE ${module}
    PYTHON_PATH $<TARGET_FILE_DIR:${target}>
    DEPENDS ${target}
    OUTPUT ${module}.pyi
  )
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/${module}.pyi DESTINATION p4est4py)
endforeach()
