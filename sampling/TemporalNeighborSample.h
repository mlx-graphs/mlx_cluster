#pragma once

// Disjoint (one subgraph per seed) and temporal neighbor sampling over CSC,
// with pyg-lib's semantics (`disjoint=True`, `temporal_strategy`).
//
// Every seed gets its own subgraph: a node reached from two seeds appears
// once per seed, and every output node records the position of its seed
// (`batch`). With time, a neighbor is only valid for a seed if its time is
// not later than the seed's: the in-edges of every node must be sorted by
// time in the CSC, so the valid ones form a prefix of each column, found by
// binary search.
//
// The output order is deterministic given the random draws: the frontier of
// every hop is visited in order of local id, the sampled positions of a node
// in increasing order (or in draw order for random samples), and a node gets
// a new local id the first time its seed reaches it. With all neighbors
// (`k < 0`, or at most `k` valid ones without replacement) or
// `temporal_strategy="last"`, the result is the same as mlx-graphs' NumPy
// sampler and pyg-lib's.

#include <cstdint>
#include <vector>

namespace mlx_cluster {

struct TemporalSampleOutput {
  std::vector<int64_t> node;   // global id of every sampled node, seeds first
  std::vector<int64_t> batch;  // position of the seed of every node
  std::vector<int64_t> row;    // local source (sampled neighbor) of each edge
  std::vector<int64_t> col;    // local target of each edge
  std::vector<int64_t> edge;   // CSC position of each edge
  std::vector<int64_t> num_sampled_nodes;  // seeds, then new nodes per hop
  std::vector<int64_t> num_sampled_edges;  // sampled edges per hop
};

// `seed_time` and `csc_time` are both null (no time) or both set. T is
// int64_t or double. `last` keeps the k most recent valid neighbors instead
// of sampling uniformly. Throws std::invalid_argument / std::out_of_range on
// malformed input.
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
    uint64_t rng_seed);

}  // namespace mlx_cluster
