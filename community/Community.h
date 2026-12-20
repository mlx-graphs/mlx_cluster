#pragma once

#include <vector>

#include <mlx/array.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>

namespace mx = mlx::core;

/**
 * Kernels of parallel Louvain community detection (used by
 * mlx_graphs.algorithms.community). A graph level is a list of arcs
 * (src, dst, w) sorted by (src, dst), given as a CSR (rowptr, col, w);
 * every node u has a community comm[u], a weighted degree k[u], and every
 * community c a total degree sigma[c].
 *
 * Indices are int32, weights float32. None of the ops is differentiable.
 */
namespace mlx_community {

/**
 * Start of every group of a sorted key array:
 *
 *   start[idx[i]] = i   for every i with flag[i]   (other slots: total)
 *
 * idx is non-decreasing, so flagged entries never write the same slot: no
 * atomics. Inputs: idx int32 [T], flag bool [T]. Output: int32 [size].
 */
class SegmentStarts : public mx::Primitive {
 public:
  SegmentStarts(mx::Stream stream, int size, int total)
      : mx::Primitive(stream), size_(size), total_(total) {}
  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override;
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override;
  const char* name() const override {
    return "SegmentStarts";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    auto* o = dynamic_cast<const SegmentStarts*>(&other);
    return o && o->size_ == size_ && o->total_ == total_;
  }

 private:
  int size_;
  int total_;
};

/**
 * Sum of every contiguous range, one thread per range (no atomics):
 *
 *   sums[j] = sum(vals[start[j] : end[j]])
 *
 * Inputs: vals float32 [T], start int32 [S], end int32 [S].
 * Output: float32 [S].
 */
class SegmentSum : public mx::Primitive {
 public:
  explicit SegmentSum(mx::Stream stream) : mx::Primitive(stream) {}
  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override;
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override;
  const char* name() const override {
    return "SegmentSum";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    return dynamic_cast<const SegmentSum*>(&other) != nullptr;
  }
};

/**
 * Local-moving proposals of one parallel sweep, for every node u with at
 * most `hub_threshold` arcs (hub rows get target -2, see LouvainHub).
 *
 * u scores every neighbouring community c != comm[u]:
 *     score(c) = w(u, c) - g * k[u] * sigma[c]
 * and compares the best one (ties: smallest hash of c, salted per sweep)
 * with staying:
 *     stay = w(u, comm[u]) - g * k[u] * (sigma[comm[u]] - k[u])
 * It moves only if the best beats staying and lies on the side allowed by
 * the up-down rule (parity 0: smaller id than comm[u], 1: larger).
 * Inactive nodes (pending[u] == 0, age[u] >= 2 and age >= 2 for all
 * neighbours) keep their community without being scored.
 *
 * Inputs: rowptr int32 [n+1], col int32 [A], w float32 [A], comm int32 [n],
 *   k float32 [n], sigma float32 [n], parity int32 [1], age int32 [n],
 *   pending int32 [n], salt uint32 [1].
 * Outputs: target int32 [n], slack float32 [n] (best - stay when moving).
 * GPU: one SIMD group (32 threads) per node, no atomics, no sort.
 */
class LouvainMove : public mx::Primitive {
 public:
  LouvainMove(mx::Stream stream, float g, int hub_threshold)
      : mx::Primitive(stream), g_(g), hub_threshold_(hub_threshold) {}
  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override;
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override;
  const char* name() const override {
    return "LouvainMove";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    auto* o = dynamic_cast<const LouvainMove*>(&other);
    return o && o->g_ == g_ && o->hub_threshold_ == hub_threshold_;
  }

 private:
  float g_;
  int hub_threshold_;
};

/**
 * Same proposals as LouvainMove for the hub rows (nodes hub_nodes[i]).
 *
 * GPU: one threadgroup (256 threads) per hub. The weight to every
 * neighbouring community is accumulated in a hash table in threadgroup
 * memory (`tg_slots` slots, 2048 or 8); if the row has more distinct
 * communities, the threadgroup redoes it in its own table in device memory
 * (hub_off[i], hub_size[i] >= 2 * degree; scratch_total = sum(hub_size)).
 *
 * Inputs: rowptr, col, w, comm, k, sigma, parity (as LouvainMove),
 *   hub_nodes int32 [H], hub_off int32 [H], hub_size int32 [H],
 *   age int32 [n], pending int32 [n], salt uint32 [1].
 * Outputs: target int32 [H], slack float32 [H].
 */
class LouvainHub : public mx::Primitive {
 public:
  LouvainHub(mx::Stream stream, float g, int tg_slots, int scratch_total)
      : mx::Primitive(stream),
        g_(g),
        tg_slots_(tg_slots),
        scratch_total_(scratch_total) {}
  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override;
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override;
  const char* name() const override {
    return "LouvainHub";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    auto* o = dynamic_cast<const LouvainHub*>(&other);
    return o && o->g_ == g_ && o->tg_slots_ == tg_slots_ &&
        o->scratch_total_ == scratch_total_;
  }

 private:
  float g_;
  int tg_slots_;
  int scratch_total_;
};

/**
 * Change of the community totals when nodes move from old_comm to new_comm:
 *
 *   delta[new_comm[i]] += k[i],  delta[old_comm[i]] -= k[i]   if they differ
 *
 * GPU: atomic adds only for the nodes that move, so late sweeps (few
 * movers) have almost no contention.
 * Inputs: old_comm int32 [n], new_comm int32 [n], k float32 [n].
 * Output: float32 [n].
 */
class SigmaDelta : public mx::Primitive {
 public:
  explicit SigmaDelta(mx::Stream stream) : mx::Primitive(stream) {}
  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override;
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override;
  const char* name() const override {
    return "SigmaDelta";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    return dynamic_cast<const SigmaDelta*>(&other) != nullptr;
  }
};

mx::array segment_starts(
    const mx::array& idx,
    const mx::array& flag,
    int size,
    int total,
    mx::StreamOrDevice s = {});

mx::array segment_sum(
    const mx::array& vals,
    const mx::array& start,
    const mx::array& end,
    mx::StreamOrDevice s = {});

std::vector<mx::array> louvain_move(
    const mx::array& rowptr,
    const mx::array& col,
    const mx::array& w,
    const mx::array& comm,
    const mx::array& k,
    const mx::array& sigma,
    const mx::array& parity,
    const mx::array& age,
    const mx::array& pending,
    const mx::array& salt,
    float g,
    int hub_threshold,
    mx::StreamOrDevice s = {});

std::vector<mx::array> louvain_hub(
    const mx::array& rowptr,
    const mx::array& col,
    const mx::array& w,
    const mx::array& comm,
    const mx::array& k,
    const mx::array& sigma,
    const mx::array& parity,
    const mx::array& hub_nodes,
    const mx::array& hub_off,
    const mx::array& hub_size,
    const mx::array& age,
    const mx::array& pending,
    const mx::array& salt,
    float g,
    int scratch_total,
    int tg_slots = 2048,
    mx::StreamOrDevice s = {});

mx::array sigma_delta(
    const mx::array& old_comm,
    const mx::array& new_comm,
    const mx::array& k,
    mx::StreamOrDevice s = {});

} // namespace mlx_community
