#pragma once

#include <cstddef>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <utility>
#include <vector>

namespace p4est4py {
/// New array that takes over the memory of a vector, with rows of shape N
template<nanobind::ssize_t... N, typename T>
auto
to_numpy(std::vector<T> values)
{
  auto* v = new std::vector<T>(std::move(values));
  const nanobind::capsule owner(
    v, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  const std::size_t num_rows = v->size() / (std::size_t{ 1 } * ... * N);
  return nanobind::ndarray<nanobind::numpy, T, nanobind::shape<-1, N...>>(
    v->data(), { num_rows, N... }, owner);
}
} // namespace p4est4py
