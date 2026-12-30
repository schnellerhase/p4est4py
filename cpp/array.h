#pragma once

#include <cstddef>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace p4est4py {
/// New array that takes over the memory of a vector, with rows of shape N
template<nb::ssize_t... N, typename T>
auto
to_numpy(std::vector<T>&& values)
{
  auto* v = new std::vector<T>(std::move(values));
  const nb::capsule owner(
    v, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  const std::size_t num_rows = v->size() / (std::size_t{ 1 } * ... * N);
  return nb::ndarray<nb::numpy, T, nb::shape<-1, N...>>(
    v->data(), { num_rows, N... }, owner);
}

/// Size of a row in bytes. Raise unless there are num_rows of them.
inline std::size_t
row_size(const nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& array,
         std::size_t num_rows)
{
  if (array.ndim() == 0 or array.shape(0) != num_rows)
    throw std::invalid_argument("There must be one row for each quadrant");
  std::size_t size = array.itemsize();
  for (std::size_t i = 1; i < array.ndim(); ++i)
    size *= array.shape(i);
  return size;
}

/// New array with num_rows rows like those of another one
inline nb::ndarray<nb::numpy>
new_rows(const nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& like,
         std::size_t num_rows)
{
  std::vector<std::size_t> shape(like.shape_ptr(),
                                 like.shape_ptr() + like.ndim());
  const std::size_t size = num_rows * row_size(like, shape[0]);
  shape[0] = num_rows;
  auto* data = new std::byte[size];
  const nb::capsule owner(
    data, [](void* p) noexcept { delete[] static_cast<std::byte*>(p); });
  return { data, shape.size(), shape.data(), owner, nullptr, like.dtype() };
}
} // namespace p4est4py
