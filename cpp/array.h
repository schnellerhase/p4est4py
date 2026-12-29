#pragma once

#include <cstddef>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace p4est4py {
/// New array that takes over the memory of a vector, with rows of shape N
template<nb::ssize_t... N, typename T>
auto
to_numpy(std::vector<T> values)
{
  auto* v = new std::vector<T>(std::move(values));
  const nb::capsule owner(
    v, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  const std::size_t num_rows = v->size() / (std::size_t{ 1 } * ... * N);
  return nb::ndarray<nb::numpy, T, nb::shape<-1, N...>>(
    v->data(), { num_rows, N... }, owner);
}
} // namespace p4est4py
