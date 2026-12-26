#include "sampling/TemporalNeighborSample.h"

#include <algorithm>
#include <random>
#include <stdexcept>
#include <string>

#include "parallel_hashmap/phmap.h"

namespace mlx_cluster {

namespace {

// One node of the current frontier.
struct FrontierNode {
  int64_t local;
  int64_t node;
  int64_t batch;
};

// Appends `k` distinct offsets in [0, count) to `out` (count > k > 0), drawn
// uniformly with Robert Floyd's algorithm: for j = count - k .. count - 1,
// draw t in [0, j] and take j instead if t was already taken.
void floyd_offsets(int64_t count, int64_t k, std::mt19937_64& gen,
                   std::vector<int64_t>& out,
                   phmap::flat_hash_set<int64_t>& seen) {
  const size_t first = out.size();
  const bool small = k <= 64;  // a linear scan beats hashing for small k
  if (!small) seen.clear();
  for (int64_t j = count - k; j < count; ++j) {
    std::uniform_int_distribution<int64_t> dist(0, j);
    int64_t t = dist(gen);
    bool taken;
    if (small) {
      taken = std::find(out.begin() + first, out.end(), t) != out.end();
    } else {
      taken = !seen.insert(t).second;
    }
    if (taken) {
      t = j;  // j is never taken yet: earlier draws were all < j
      if (!small) seen.insert(t);
    }
    out.push_back(t);
  }
}

// Prefetch hint (no effect on results).
inline void prefetch(const void* p) {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p);
#else
  (void)p;
#endif
}

// The window [start[i], end[i]) of valid in-edges of every frontier node:
// its CSC column, cut at the first entry later than its seed's time (with
// time). On large graphs these reads are random and miss the cache, so the
// binary searches of kGroup nodes run side by side: their memory reads are
// independent and overlap, instead of waiting one after another.
template <typename T>
void frontier_windows(const std::vector<FrontierNode>& frontier,
                      const int64_t* colptr, const T* seed_time,
                      const T* csc_time, bool temporal,
                      std::vector<int64_t>& start, std::vector<int64_t>& end) {
  constexpr size_t kGroup = 16;
  const size_t n = frontier.size();
  start.resize(n);
  end.resize(n);
  for (size_t i = 0; i < n; ++i) {
    if (i + kGroup < n) prefetch(colptr + frontier[i + kGroup].node);
    start[i] = colptr[frontier[i].node];
    end[i] = colptr[frontier[i].node + 1];
  }
  if (!temporal) return;
  int64_t lo[kGroup], hi[kGroup];
  T bound[kGroup];
  for (size_t g0 = 0; g0 < n; g0 += kGroup) {
    const size_t m = std::min(kGroup, n - g0);
    bool active = false;
    for (size_t g = 0; g < m; ++g) {
      lo[g] = start[g0 + g];
      hi[g] = end[g0 + g];
      bound[g] = seed_time[frontier[g0 + g].batch];
      active |= lo[g] < hi[g];
    }
    // upper bound: first position whose time is greater than the bound
    while (active) {
      active = false;
      for (size_t g = 0; g < m; ++g) {
        if (lo[g] < hi[g]) {
          const int64_t mid = lo[g] + (hi[g] - lo[g]) / 2;
          if (csc_time[mid] <= bound[g]) {
            lo[g] = mid + 1;
          } else {
            hi[g] = mid;
          }
          active |= lo[g] < hi[g];
        }
      }
    }
    for (size_t g = 0; g < m; ++g) end[g0 + g] = lo[g];
  }
}

}  // namespace

template <typename T>
TemporalSampleOutput temporal_neighbor_sample(
    const int64_t* colptr,
    int64_t num_nodes,
    const int64_t* row,
    int64_t num_entries,
    const int64_t* seeds,
    int64_t num_seeds,
    const std::vector<int64_t>& num_neighbors,
    const T* seed_time,
    const T* csc_time,
    bool replace,
    bool last,
    uint64_t rng_seed) {
  if (num_nodes < 0) {
    throw std::invalid_argument("colptr must have at least one entry");
  }
  if (colptr[0] != 0 || colptr[num_nodes] != num_entries) {
    throw std::invalid_argument(
        "colptr must start at 0 and end at the number of CSC entries (" +
        std::to_string(num_entries) + "), got " + std::to_string(colptr[0]) +
        " .. " + std::to_string(colptr[num_nodes]));
  }
  const bool temporal = seed_time != nullptr && csc_time != nullptr;

  TemporalSampleOutput out;
  std::mt19937_64 gen(rng_seed);

  // node -> local id, one small map per seed: the frontier of every hop is
  // grouped by seed (see below), so the map in use stays in cache, unlike
  // one large map keyed by (seed, node).
  std::vector<phmap::flat_hash_map<int64_t, int64_t>> to_local(
      static_cast<size_t>(num_seeds));

  // Rough output size per seed, to avoid regrowing in the common case.
  double per_seed = 1.0, layer = 1.0, edges_per_seed = 0.0;
  for (int64_t k : num_neighbors) {
    layer *= (k < 0 ? 10.0 : static_cast<double>(k));
    per_seed += layer;
    edges_per_seed += layer;
  }
  const double total = per_seed * static_cast<double>(num_seeds);
  const size_t node_guess = static_cast<size_t>(std::min(total, 1.6e7));
  const size_t edge_guess = static_cast<size_t>(
      std::min(edges_per_seed * static_cast<double>(num_seeds), 1.6e7));
  out.node.reserve(node_guess);
  out.batch.reserve(node_guess);
  out.row.reserve(edge_guess);
  out.col.reserve(edge_guess);
  out.edge.reserve(edge_guess);
  const size_t map_guess = static_cast<size_t>(std::min(per_seed, 1.0e5));

  std::vector<FrontierNode> frontier, next;
  frontier.reserve(static_cast<size_t>(num_seeds));
  for (int64_t b = 0; b < num_seeds; ++b) {
    const int64_t v = seeds[b];
    if (v < 0 || v >= num_nodes) {
      throw std::out_of_range("seed node " + std::to_string(v) +
                              " is out of range for a graph with " +
                              std::to_string(num_nodes) + " nodes");
    }
    out.node.push_back(v);
    out.batch.push_back(b);
    to_local[b].reserve(map_guess);
    to_local[b].emplace(v, b);  // duplicate seeds get separate maps
    frontier.push_back({b, v, b});
  }
  out.num_sampled_nodes.push_back(num_seeds);

  std::vector<int64_t> offsets;  // sampled offsets of one node, reused
  phmap::flat_hash_set<int64_t> seen;
  std::vector<int64_t> starts, ends;  // valid window of every frontier node

  // Every hop visits the frontier in order of local id. The seeds are in seed
  // order, and the new nodes of a hop are appended while visiting their
  // owners in order, so every frontier is grouped by seed, in seed order.
  for (const int64_t k : num_neighbors) {
    next.clear();
    const size_t edges_before = out.edge.size();

    frontier_windows(frontier, colptr, seed_time, csc_time, temporal, starts,
                     ends);
    for (size_t i = 0; i < frontier.size(); ++i) {
      const FrontierNode& f = frontier[i];
      if (i + 4 < frontier.size()) prefetch(row + ends[i + 4] - 1);
      int64_t start = starts[i];
      const int64_t end = ends[i];
      if (last && k >= 0) start = std::max(start, end - k);
      const int64_t count = end - start;
      if (count <= 0) continue;

      // Offsets (from `start`) of the sampled neighbors of this node.
      offsets.clear();
      if (k < 0 || (!replace && count <= k)) {
        for (int64_t o = 0; o < count; ++o) offsets.push_back(o);
      } else if (replace) {
        std::uniform_int_distribution<int64_t> dist(0, count - 1);
        for (int64_t j = 0; j < k; ++j) offsets.push_back(dist(gen));
      } else if (k > 0) {
        floyd_offsets(count, k, gen, offsets, seen);
      }

      for (const int64_t o : offsets) {
        const int64_t pos = start + o;
        const int64_t v = row[pos];
        if (v < 0 || v >= num_nodes) {
          throw std::out_of_range("row contains node " + std::to_string(v) +
                                  ", out of range for a graph with " +
                                  std::to_string(num_nodes) + " nodes");
        }
        const int64_t new_local = static_cast<int64_t>(out.node.size());
        const auto res = to_local[f.batch].try_emplace(v, new_local);
        if (res.second) {
          out.node.push_back(v);
          out.batch.push_back(f.batch);
          next.push_back({new_local, v, f.batch});
        }
        out.row.push_back(res.first->second);
        out.col.push_back(f.local);
        out.edge.push_back(pos);
      }
    }

    out.num_sampled_nodes.push_back(static_cast<int64_t>(next.size()));
    out.num_sampled_edges.push_back(
        static_cast<int64_t>(out.edge.size() - edges_before));
    frontier.swap(next);
  }
  return out;
}

template TemporalSampleOutput temporal_neighbor_sample<int64_t>(
    const int64_t*, int64_t, const int64_t*, int64_t, const int64_t*, int64_t,
    const std::vector<int64_t>&, const int64_t*, const int64_t*, bool, bool,
    uint64_t);
template TemporalSampleOutput temporal_neighbor_sample<double>(
    const int64_t*, int64_t, const int64_t*, int64_t, const int64_t*, int64_t,
    const std::vector<int64_t>&, const double*, const double*, bool, bool,
    uint64_t);

}  // namespace mlx_cluster
