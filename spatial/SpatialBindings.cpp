#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "spatial/RadiusCellList.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using Points =
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Batch =
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// A NumPy array that takes ownership of `v` (no copy).
nb::ndarray<nb::numpy, int64_t, nb::ndim<1>> owned_array(
    std::vector<int64_t>&& v) {
  auto* owned = new std::vector<int64_t>(std::move(v));
  nb::capsule owner(owned, [](void* p) noexcept {
    delete static_cast<std::vector<int64_t>*>(p);
  });
  size_t shape[1] = {owned->size()};
  return nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(
      owned->data(), 1, shape, owner);
}

} // namespace

void register_spatial(nb::module_& m) {
  m.def(
      "_radius_cell_list",
      [](Points x,
         Points y,
         Batch batch_x,
         Batch batch_y,
         int64_t num_graphs,
         double r,
         int64_t max_num_neighbors,
         bool exclude_self,
         int64_t max_candidates,
         int num_threads) -> nb::object {
        const size_t dims = x.shape(1);
        if (y.shape(1) != dims) {
          throw std::invalid_argument(
              "x and y must have the same number of coordinates");
        }
        if (dims < 1 || dims > 3) {
          throw std::invalid_argument("points must have 1 to 3 coordinates");
        }
        if (batch_x.shape(0) != x.shape(0) || batch_y.shape(0) != y.shape(0)) {
          throw std::invalid_argument(
              "batch_x and batch_y must have one entry per point");
        }
        mlx_cluster::RadiusOutput out;
        {
          // Pure C++ on host memory: let other Python threads run meanwhile.
          nb::gil_scoped_release release;
          out = mlx_cluster::radius_cell_list(
              x.data(), static_cast<int64_t>(x.shape(0)), y.data(),
              static_cast<int64_t>(y.shape(0)), static_cast<int>(dims),
              batch_x.data(), batch_y.data(), num_graphs, r,
              max_num_neighbors, exclude_self, max_candidates, num_threads);
        }
        if (!out.ok) {
          return nb::none();
        }
        return nb::make_tuple(
            owned_array(std::move(out.query)),
            owned_array(std::move(out.neighbor)));
      },
      "x"_a, "y"_a, "batch_x"_a, "batch_y"_a, "num_graphs"_a, "r"_a,
      "max_num_neighbors"_a, "exclude_self"_a, "max_candidates"_a,
      "num_threads"_a,
      R"(
          Low-level radius search with a cell list on NumPy arrays. Prefer
          :func:`mlx_cluster.radius_cell_list`.
      )");
}
