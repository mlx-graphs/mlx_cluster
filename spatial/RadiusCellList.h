#pragma once

#include <cstdint>
#include <vector>

namespace mlx_cluster {

struct RadiusOutput {
  // false when the search would compare more than `max_candidates` pairs
  bool ok = true;
  // pairs (query, neighbor), sorted by query then by neighbor index
  std::vector<int64_t> query;
  std::vector<int64_t> neighbor;
};

// For each point of y, the points of x of the same graph at a squared
// euclidean distance smaller than r * r (in float32), found with a cell list:
// space is cut into cells of side r per graph, and each query is only compared
// with the points of its own and adjacent cells.
//
// x: [nx, dims] and y: [ny, dims] float32, row-major, dims in 1..3.
// batch_x / batch_y: graph of each point; points whose graph is not in
// [0, num_graphs) are ignored.
// max_num_neighbors: keep the closest ones (the smallest index first among
// equal distances); negative for no limit.
// exclude_self: skip the pairs (i, i).
// max_candidates: give up (ok = false) if more pairs would be compared;
// negative for no limit.
// num_threads: 0 for automatic.
RadiusOutput radius_cell_list(
    const float* x,
    int64_t nx,
    const float* y,
    int64_t ny,
    int dims,
    const int64_t* batch_x,
    const int64_t* batch_y,
    int64_t num_graphs,
    double r,
    int64_t max_num_neighbors,
    bool exclude_self,
    int64_t max_candidates,
    int num_threads);

} // namespace mlx_cluster
