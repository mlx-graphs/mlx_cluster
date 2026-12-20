// Kernels of parallel Louvain community detection (see Community.h).
//
// A graph level is a CSR (rowptr, col, w) of arcs sorted by (src, dst);
// comm[u] is the community of node u, k[u] its weighted degree and
// sigma[c] the total degree of community c. Indices are int32.

#include <metal_atomic>
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

constant constexpr int LOUVAIN_EMPTY = -1;
constant constexpr int LOUVAIN_BIG = 2147483647;

// Tie-break hash, identical to mlx_graphs (uint32 arithmetic wraps): among
// equally good communities the smallest hash wins. The salt changes every
// sweep so ties do not always flood towards the same ids.
inline uint louvain_tie(int c, uint salt) {
  return uint(c) * 2654435761u + salt;
}

// Float add on a uint atomic (threadgroup memory has no float atomics).
inline void louvain_add_float(threadgroup atomic_uint* slot, float v) {
  uint old = atomic_load_explicit(slot, memory_order_relaxed);
  while (!atomic_compare_exchange_weak_explicit(
      slot, &old, as_type<uint>(as_type<float>(old) + v),
      memory_order_relaxed, memory_order_relaxed)) {
  }
}

inline void louvain_add_float(device atomic_uint* slot, float v) {
  uint old = atomic_load_explicit(slot, memory_order_relaxed);
  while (!atomic_compare_exchange_weak_explicit(
      slot, &old, as_type<uint>(as_type<float>(old) + v),
      memory_order_relaxed, memory_order_relaxed)) {
  }
}

// ---------------------------------------------------------------------------
// Contention-free segmented reductions. Scatter-adds where many elements hit
// the same slot serialise on Apple GPUs (float atomics: 145k adds into one
// slot take ~800 ms vs ~0.3 ms into distinct slots). The data is sorted, so
// every group is a contiguous range: mark where each range starts, then sum
// each range with one thread.
// ---------------------------------------------------------------------------
[[kernel]] void louvain_fill_i32(
    device int* out [[buffer(0)]],
    constant int& value [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  if (i < size) {
    out[i] = value;
  }
}

[[kernel]] void louvain_segment_starts(
    const device int* idx [[buffer(0)]],
    const device bool* flag [[buffer(1)]],
    device int* start [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i < total && flag[i]) {
    start[idx[i]] = int(i);
  }
}

[[kernel]] void louvain_segment_sum(
    const device float* vals [[buffer(0)]],
    const device int* start [[buffer(1)]],
    const device int* end [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint j [[thread_position_in_grid]]) {
  if (j >= size) {
    return;
  }
  float acc = 0.0f;
  for (int t = start[j]; t < end[j]; ++t) {
    acc += vals[t];
  }
  sums[j] = acc;
}

// ---------------------------------------------------------------------------
// Local moving, one SIMD group (32 threads) per node. Each lane scores the
// communities of its neighbours; the weight to a community is summed by
// rescanning the row (no hash table, no atomics, deterministic). Rows with
// more than hub_threshold arcs get -2 and are handled by louvain_hub_move.
// ---------------------------------------------------------------------------
[[kernel]] void louvain_local_move(
    const device int* rowptr [[buffer(0)]],
    const device int* col [[buffer(1)]],
    const device float* w [[buffer(2)]],
    const device int* comm [[buffer(3)]],
    const device float* k [[buffer(4)]],
    const device float* sigma [[buffer(5)]],
    const device int* parity [[buffer(6)]],
    const device int* age [[buffer(7)]],
    const device int* pending [[buffer(8)]],
    const device uint* tiesalt [[buffer(9)]],
    device int* out [[buffer(10)]],
    device float* slack [[buffer(11)]],
    constant float& g [[buffer(12)]],
    constant int& hub [[buffer(13)]],
    constant uint& n [[buffer(14)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint u = gid / 32;
  if (u >= n) {
    return;
  }
  const int begin = rowptr[u];
  const int end = rowptr[u + 1];
  const int own = comm[u];
  if (end - begin > hub) {
    if (lane == 0) {
      out[u] = -2;
      slack[u] = 0.0f;
    }
    return;
  }
  // Skip nodes whose neighbourhood did not change: u is active if it or a
  // neighbour changed lately (age < 2) or its last proposal was not applied.
  bool act = pending[u] != 0 || age[u] < 2;
  if (!act) {
    bool seen = false;
    for (int j = begin + int(lane); j < end; j += 32) {
      seen = seen || age[col[j]] < 2;
    }
    act = simd_any(seen);
  }
  if (!act) {
    if (lane == 0) {
      out[u] = own;
      slack[u] = 0.0f;
    }
    return;
  }
  const int par = parity[0];
  const float ku = k[u];
  const int me = int(u);

  // weight from u to its own community (self arcs excluded)
  float w_own = 0.0f;
  for (int j = begin + int(lane); j < end; j += 32) {
    const int v = col[j];
    if (v != me && comm[v] == own) {
      w_own += w[j];
    }
  }
  w_own = simd_sum(w_own);
  const float stay = w_own - g * ku * (sigma[own] - ku);

  // Score every neighbouring community; the up-down rule is applied to the
  // winner only (a node whose best is on the wrong side waits a sweep).
  const uint salt = tiesalt[0];
  float best = -INFINITY;
  int best_c = LOUVAIN_BIG;
  uint best_h = 0xffffffffu;
  for (int j = begin + int(lane); j < end; j += 32) {
    const int v = col[j];
    if (v == me) {
      continue;
    }
    const int c = comm[v];
    if (c == own || c == best_c) {
      continue;
    }
    float wc = 0.0f;
    for (int t = begin; t < end; ++t) {
      const int x = col[t];
      if (x != me && comm[x] == c) {
        wc += w[t];
      }
    }
    const float score = wc - g * ku * sigma[c];
    const uint h = louvain_tie(c, salt);
    if (score > best || (score == best && h < best_h)) {
      best = score;
      best_c = c;
      best_h = h;
    }
  }
  const float bmax = simd_max(best);
  const uint hb = simd_min(best == bmax ? best_h : 0xffffffffu);
  const int bc = simd_min((best == bmax && best_h == hb) ? best_c : LOUVAIN_BIG);
  if (lane == 0) {
    const float eps = 1e-6f * (fabs(stay) + 1e-6f);
    const bool side = (par == 0) ? (bc < own) : (bc > own);
    const bool moves = bc != LOUVAIN_BIG && side && bmax > stay + eps;
    out[u] = moves ? bc : own;
    slack[u] = moves ? bmax - stay : 0.0f;
  }
}

// ---------------------------------------------------------------------------
// Hub rows: one threadgroup of TPB threads per row. The weight to each
// neighbouring community is accumulated in a hash table in threadgroup
// memory; if the row has more distinct communities than TG_SLOTS, the
// threadgroup redoes it in its own device table (size >= 2 * degree).
// Same scores and tie-breaking as louvain_local_move.
// ---------------------------------------------------------------------------
template <int TG_SLOTS, int TPB>
[[kernel]] void louvain_hub_move(
    const device int* rowptr [[buffer(0)]],
    const device int* col [[buffer(1)]],
    const device float* w [[buffer(2)]],
    const device int* comm [[buffer(3)]],
    const device float* k [[buffer(4)]],
    const device float* sigma [[buffer(5)]],
    const device int* parity [[buffer(6)]],
    const device int* hub_nodes [[buffer(7)]],
    const device int* hub_off [[buffer(8)]],
    const device int* hub_size [[buffer(9)]],
    const device int* age [[buffer(10)]],
    const device int* pending [[buffer(11)]],
    const device uint* tiesalt [[buffer(12)]],
    device int* out [[buffer(13)]],
    device float* hslack [[buffer(14)]],
    device atomic_int* skeys [[buffer(15)]],
    device atomic_uint* svals [[buffer(16)]],
    constant float& g [[buffer(17)]],
    uint hub_i [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  constexpr int NSIMD = TPB / 32;
  threadgroup atomic_int tkeys[TG_SLOTS];
  threadgroup atomic_uint tvals[TG_SLOTS];
  threadgroup atomic_int overflow;
  threadgroup atomic_int active;
  threadgroup float red_best[NSIMD];
  threadgroup int red_c[NSIMD];
  threadgroup uint red_h[NSIMD];
  threadgroup float red_own[NSIMD];

  const int u = hub_nodes[hub_i];
  const int begin = rowptr[u];
  const int end = rowptr[u + 1];
  const int own = comm[u];
  const float ku = k[u];
  const int par = parity[0];
  const int off = hub_off[hub_i];
  const int size = hub_size[hub_i];

  if (tid == 0) {
    atomic_store_explicit(
        &active, (pending[u] != 0 || age[u] < 2) ? 1 : 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (atomic_load_explicit(&active, memory_order_relaxed) == 0) {
    bool seen = false;
    for (int j = begin + int(tid); j < end && !seen; j += TPB) {
      seen = age[col[j]] < 2;
    }
    if (seen) {
      atomic_store_explicit(&active, 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (atomic_load_explicit(&active, memory_order_relaxed) == 0) {
    if (tid == 0) {
      out[hub_i] = own;
      hslack[hub_i] = 0.0f;
    }
    return;
  }

  for (int i = int(tid); i < TG_SLOTS; i += TPB) {
    atomic_store_explicit(&tkeys[i], LOUVAIN_EMPTY, memory_order_relaxed);
    atomic_store_explicit(&tvals[i], 0u, memory_order_relaxed);
  }
  if (tid == 0) {
    atomic_store_explicit(&overflow, 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 1. accumulate w(u, c) in the threadgroup table
  for (int j = begin + int(tid); j < end; j += TPB) {
    if (atomic_load_explicit(&overflow, memory_order_relaxed) != 0) {
      break;
    }
    const int v = col[j];
    if (v == u) {
      continue;
    }
    const int c = comm[v];
    uint h = (uint(c) * 2654435761u) & uint(TG_SLOTS - 1);
    bool placed = false;
    for (int probe = 0; probe < TG_SLOTS;) {
      int expected = LOUVAIN_EMPTY;
      if (atomic_compare_exchange_weak_explicit(
              &tkeys[h], &expected, c, memory_order_relaxed,
              memory_order_relaxed) ||
          expected == c) {
        louvain_add_float(&tvals[h], w[j]);
        placed = true;
        break;
      }
      if (expected == LOUVAIN_EMPTY) {
        continue; // spurious failure of the weak exchange: retry
      }
      h = (h + 1) & uint(TG_SLOTS - 1);
      ++probe;
    }
    if (!placed) {
      atomic_store_explicit(&overflow, 1, memory_order_relaxed);
      break;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool use_dev =
      atomic_load_explicit(&overflow, memory_order_relaxed) != 0;

  // 2. overflow: redo it in this hub's device table
  if (use_dev) {
    for (int i = int(tid); i < size; i += TPB) {
      atomic_store_explicit(&skeys[off + i], LOUVAIN_EMPTY, memory_order_relaxed);
      atomic_store_explicit(&svals[off + i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int j = begin + int(tid); j < end; j += TPB) {
      const int v = col[j];
      if (v == u) {
        continue;
      }
      const int c = comm[v];
      uint h = (uint(c) * 2654435761u) & uint(size - 1);
      while (true) {
        int expected = LOUVAIN_EMPTY;
        if (atomic_compare_exchange_weak_explicit(
                &skeys[off + h], &expected, c, memory_order_relaxed,
                memory_order_relaxed) ||
            expected == c) {
          louvain_add_float(&svals[off + h], w[j]);
          break;
        }
        if (expected != LOUVAIN_EMPTY) {
          h = (h + 1) & uint(size - 1);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  // 3. score every community in the table
  const uint salt = tiesalt[0];
  float best = -INFINITY;
  int best_c = LOUVAIN_BIG;
  uint best_h = 0xffffffffu;
  float w_own = 0.0f;
  const int slots = use_dev ? size : TG_SLOTS;
  for (int i = int(tid); i < slots; i += TPB) {
    int c;
    float wc;
    if (use_dev) {
      c = atomic_load_explicit(&skeys[off + i], memory_order_relaxed);
      wc = as_type<float>(
          atomic_load_explicit(&svals[off + i], memory_order_relaxed));
    } else {
      c = atomic_load_explicit(&tkeys[i], memory_order_relaxed);
      wc = as_type<float>(atomic_load_explicit(&tvals[i], memory_order_relaxed));
    }
    if (c == LOUVAIN_EMPTY) {
      continue;
    }
    if (c == own) {
      w_own += wc;
      continue;
    }
    const float score = wc - g * ku * sigma[c];
    const uint h = louvain_tie(c, salt);
    if (score > best || (score == best && h < best_h)) {
      best = score;
      best_c = c;
      best_h = h;
    }
  }

  // 4. reduce over the threadgroup; ties go to the smallest hash
  const float sb = simd_max(best);
  const uint sh = simd_min(best == sb ? best_h : 0xffffffffu);
  const int sc = simd_min((best == sb && best_h == sh) ? best_c : LOUVAIN_BIG);
  const float so = simd_sum(w_own);
  if (lane == 0) {
    red_best[simd] = sb;
    red_c[simd] = sc;
    red_h[simd] = sh;
    red_own[simd] = so;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float bmax = -INFINITY;
    int bc = LOUVAIN_BIG;
    uint bh = 0xffffffffu;
    float wo = 0.0f;
    for (int s = 0; s < NSIMD; ++s) {
      wo += red_own[s];
      if (red_best[s] > bmax || (red_best[s] == bmax && red_h[s] < bh)) {
        bmax = red_best[s];
        bc = red_c[s];
        bh = red_h[s];
      }
    }
    const float stay = wo - g * ku * (sigma[own] - ku);
    const float eps = 1e-6f * (fabs(stay) + 1e-6f);
    const bool side = (par == 0) ? (bc < own) : (bc > own);
    const bool moves = bc != LOUVAIN_BIG && side && bmax > stay + eps;
    out[hub_i] = moves ? bc : own;
    hslack[hub_i] = moves ? bmax - stay : 0.0f;
  }
}

// ---------------------------------------------------------------------------
// Change of the community totals: atomics only for nodes that move, so late
// sweeps (few movers) have almost no contention. delta must be zeroed first.
// ---------------------------------------------------------------------------
[[kernel]] void louvain_sigma_delta(
    const device int* old_comm [[buffer(0)]],
    const device int* new_comm [[buffer(1)]],
    const device float* k [[buffer(2)]],
    device atomic<float>* delta [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= n) {
    return;
  }
  const int a = old_comm[i];
  const int b = new_comm[i];
  if (a != b) {
    atomic_fetch_add_explicit(&delta[b], k[i], memory_order_relaxed);
    atomic_fetch_add_explicit(&delta[a], -k[i], memory_order_relaxed);
  }
}

[[kernel]] void louvain_zero_f32(
    device float* out [[buffer(0)]],
    constant uint& size [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  if (i < size) {
    out[i] = 0.0f;
  }
}

#define instantiate_hub(name, slots) \
  template [[host_name(name)]] [[kernel]] decltype(louvain_hub_move<slots, 256>) \
      louvain_hub_move<slots, 256>;

instantiate_hub("louvain_hub_move_2048", 2048)
instantiate_hub("louvain_hub_move_8", 8)
