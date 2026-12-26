#include "spatial/RadiusCellList.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>

// The distances must be rounded exactly as NumPy and MLX round them (one
// float32 rounding per operation), so that the same pairs are found at the
// edge of the radius: no fused multiply-adds.
#pragma STDC FP_CONTRACT OFF
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace mlx_cluster {

namespace {

struct Range {
  int64_t begin;
  int64_t end;
};

// Neighbors of the queries of one block of query cells.
struct Block {
  std::vector<int64_t> neighbor;
  std::vector<int64_t> count; // per query, in the order of the block
};

} // namespace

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
    int num_threads) {
  if (dims < 1 || dims > 3) {
    throw std::invalid_argument("points must have 1 to 3 coordinates");
  }
  if (!(r > 0.0) || !std::isfinite(r)) {
    throw std::invalid_argument("r must be positive and finite");
  }
  RadiusOutput out;
  if (nx == 0 || ny == 0 || num_graphs <= 0) {
    return out;
  }
  // Cells slightly larger than r, so that rounding can't put two points
  // closer than r in cells that are not adjacent.
  const double side = r * (1.0 + 1e-5);
  // NumPy compares a float32 distance with the float32 rounding of r * r.
  const float r2 = static_cast<float>(r * r);

  // Points of valid graphs, and the origin of the cells of each graph.
  std::vector<int64_t> x_ids, y_ids;
  x_ids.reserve(nx);
  y_ids.reserve(ny);
  std::vector<double> origin(
      num_graphs * dims, std::numeric_limits<double>::infinity());
  auto add = [&](const float* points, const int64_t* batch, int64_t n,
                 std::vector<int64_t>& ids) {
    for (int64_t i = 0; i < n; ++i) {
      const int64_t g = batch[i];
      if (g < 0 || g >= num_graphs) {
        continue;
      }
      ids.push_back(i);
      for (int d = 0; d < dims; ++d) {
        double& o = origin[g * dims + d];
        o = std::min(o, static_cast<double>(points[i * dims + d]));
      }
    }
  };
  add(x, batch_x, nx, x_ids);
  add(y, batch_y, ny, y_ids);
  if (x_ids.empty() || y_ids.empty()) {
    return out;
  }

  // Cell coordinates, shifted by one so that the neighbors of a cell never
  // wrap around to another row or graph.
  std::array<int64_t, 3> shape{1, 1, 1};
  auto cells_of = [&](const float* points, const int64_t* batch,
                      const std::vector<int64_t>& ids) {
    std::vector<int64_t> cells(ids.size() * dims);
    for (size_t k = 0; k < ids.size(); ++k) {
      const int64_t i = ids[k];
      const int64_t g = batch[i];
      for (int d = 0; d < dims; ++d) {
        const double t =
            (static_cast<double>(points[i * dims + d]) - origin[g * dims + d]) /
            side;
        const int64_t c = static_cast<int64_t>(std::floor(t)) + 1;
        cells[k * dims + d] = c;
        shape[d] = std::max(shape[d], c + 2);
      }
    }
    return cells;
  };
  const std::vector<int64_t> cell_x = cells_of(x, batch_x, x_ids);
  const std::vector<int64_t> cell_y = cells_of(y, batch_y, y_ids);

  std::array<int64_t, 3> stride{0, 0, 0};
  long double cells_per_graph = 1;
  for (int d = dims - 1; d >= 0; --d) {
    stride[d] = static_cast<int64_t>(cells_per_graph);
    cells_per_graph *= shape[d];
  }
  if (cells_per_graph * num_graphs >= static_cast<long double>(1LL << 62)) {
    out.ok = false; // the cell keys would overflow
    return out;
  }
  const int64_t per_graph = static_cast<int64_t>(cells_per_graph);
  auto keys_of = [&](const int64_t* batch, const std::vector<int64_t>& ids,
                     const std::vector<int64_t>& cells) {
    std::vector<int64_t> keys(ids.size());
    for (size_t k = 0; k < ids.size(); ++k) {
      int64_t key = batch[ids[k]] * per_graph;
      for (int d = 0; d < dims; ++d) {
        key += cells[k * dims + d] * stride[d];
      }
      keys[k] = key;
    }
    return keys;
  };
  const std::vector<int64_t> key_x = keys_of(batch_x, x_ids, cell_x);
  const std::vector<int64_t> key_y = keys_of(batch_y, y_ids, cell_y);

  // Points of x in cell order (by index within a cell), with one contiguous
  // array per coordinate.
  std::vector<int64_t> order(x_ids.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
    return key_x[a] < key_x[b];
  });
  const int64_t nxv = static_cast<int64_t>(order.size());
  std::vector<int64_t> sorted_key(nxv), sorted_id(nxv);
  std::array<std::vector<float>, 3> coord;
  for (int d = 0; d < dims; ++d) {
    coord[d].resize(nxv);
  }
  for (int64_t j = 0; j < nxv; ++j) {
    const int64_t k = order[j];
    sorted_key[j] = key_x[k];
    sorted_id[j] = x_ids[k];
    for (int d = 0; d < dims; ++d) {
      coord[d][j] = x[x_ids[k] * dims + d];
    }
  }

  // Queries in cell order too, grouped by cell: the candidate ranges are
  // looked up once per query cell.
  std::vector<int64_t> query_order(y_ids.size());
  std::iota(query_order.begin(), query_order.end(), 0);
  std::stable_sort(
      query_order.begin(), query_order.end(),
      [&](int64_t a, int64_t b) { return key_y[a] < key_y[b]; });

  std::vector<int64_t> offsets;
  {
    const int n_off = dims == 1 ? 3 : dims == 2 ? 9 : 27;
    for (int o = 0; o < n_off; ++o) {
      int64_t off = 0;
      int rest = o;
      for (int d = 0; d < dims; ++d) {
        off += static_cast<int64_t>(rest % 3 - 1) * stride[d];
        rest /= 3;
      }
      offsets.push_back(off);
    }
  }
  const size_t n_off = offsets.size();

  std::vector<int64_t> cell_start; // first query (in query_order) of each cell
  for (size_t q = 0; q < query_order.size(); ++q) {
    if (q == 0 ||
        key_y[query_order[q]] != key_y[query_order[q - 1]]) {
      cell_start.push_back(static_cast<int64_t>(q));
    }
  }
  const size_t num_cells = cell_start.size();
  cell_start.push_back(static_cast<int64_t>(query_order.size()));

  std::vector<Range> ranges(num_cells * n_off);
  std::vector<int64_t> work(num_cells + 1, 0); // cumulative candidates
  for (size_t c = 0; c < num_cells; ++c) {
    const int64_t key = key_y[query_order[cell_start[c]]];
    int64_t candidates = 0;
    for (size_t o = 0; o < n_off; ++o) {
      const auto bounds = std::equal_range(
          sorted_key.begin(), sorted_key.end(), key + offsets[o]);
      Range& rg = ranges[c * n_off + o];
      rg.begin = bounds.first - sorted_key.begin();
      rg.end = bounds.second - sorted_key.begin();
      candidates += rg.end - rg.begin;
    }
    work[c + 1] = work[c] + candidates * (cell_start[c + 1] - cell_start[c]);
  }
  const int64_t total_work = work[num_cells];
  if (max_candidates >= 0 && total_work > max_candidates) {
    out.ok = false;
    return out;
  }

  // Blocks of query cells with about the same number of candidates, one per
  // thread; each query only depends on its own candidates, so the result does
  // not depend on the number of threads.
  int threads = num_threads > 0
      ? num_threads
      : static_cast<int>(std::min(8u, std::max(1u, std::thread::hardware_concurrency())));
  if (total_work < (1 << 16)) {
    threads = 1;
  }
  threads = static_cast<int>(
      std::min<int64_t>(threads, static_cast<int64_t>(num_cells)));
  std::vector<size_t> block_start(threads + 1, num_cells);
  block_start[0] = 0;
  for (int t = 1; t < threads; ++t) {
    const int64_t target = total_work * t / threads;
    block_start[t] = std::upper_bound(work.begin(), work.end() - 1, target) -
        work.begin();
    block_start[t] = std::max(block_start[t], block_start[t - 1]);
  }

  const int64_t k_max = max_num_neighbors;
  std::vector<Block> blocks(threads);
  auto run = [&](int t) {
    Block& block = blocks[t];
    std::vector<std::pair<float, int64_t>> found;
    const size_t c0 = block_start[t], c1 = block_start[t + 1];
    for (size_t c = c0; c < c1; ++c) {
      for (int64_t q = cell_start[c]; q < cell_start[c + 1]; ++q) {
        const int64_t query = y_ids[query_order[q]];
        std::array<float, 3> p{0.0f, 0.0f, 0.0f};
        for (int d = 0; d < dims; ++d) {
          p[d] = y[query * dims + d];
        }
        found.clear();
        for (size_t o = 0; o < n_off; ++o) {
          const Range rg = ranges[c * n_off + o];
          for (int64_t j = rg.begin; j < rg.end; ++j) {
            // same operations, in the same order, as the dense search
            float delta = p[0] - coord[0][j];
            float dist = delta * delta;
            if (dims > 1) {
              delta = p[1] - coord[1][j];
              const float sq = delta * delta;
              dist = dist + sq;
            }
            if (dims > 2) {
              delta = p[2] - coord[2][j];
              const float sq = delta * delta;
              dist = dist + sq;
            }
            if (dist < r2) {
              const int64_t id = sorted_id[j];
              if (!(exclude_self && id == query)) {
                found.emplace_back(dist, id);
              }
            }
          }
        }
        if (k_max >= 0 && static_cast<int64_t>(found.size()) > k_max) {
          // the closest ones, the smallest index first among equal distances
          std::nth_element(found.begin(), found.begin() + k_max, found.end());
          found.resize(k_max);
        }
        std::sort(found.begin(), found.end(),
                  [](const auto& a, const auto& b) { return a.second < b.second; });
        for (const auto& f : found) {
          block.neighbor.push_back(f.second);
        }
        block.count.push_back(static_cast<int64_t>(found.size()));
      }
    }
  };
  if (threads == 1) {
    run(0);
  } else {
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
      pool.emplace_back(run, t);
    }
    for (auto& th : pool) {
      th.join();
    }
  }

  // Pairs by query index: where each query's neighbors are in the blocks.
  std::vector<int64_t> count(ny, 0), source(ny, 0);
  std::vector<int> owner(ny, 0);
  for (int t = 0; t < threads; ++t) {
    int64_t pos = 0;
    int64_t q = cell_start[block_start[t]];
    for (int64_t n : blocks[t].count) {
      const int64_t query = y_ids[query_order[q++]];
      count[query] = n;
      source[query] = pos;
      owner[query] = t;
      pos += n;
    }
  }
  const int64_t total =
      std::accumulate(count.begin(), count.end(), static_cast<int64_t>(0));
  out.query.resize(total);
  out.neighbor.resize(total);
  int64_t pos = 0;
  for (int64_t query = 0; query < ny; ++query) {
    const int64_t n = count[query];
    const int64_t* from = blocks[owner[query]].neighbor.data() + source[query];
    std::fill(out.query.begin() + pos, out.query.begin() + pos + n, query);
    std::copy(from, from + n, out.neighbor.begin() + pos);
    pos += n;
  }
  return out;
}

} // namespace mlx_cluster
