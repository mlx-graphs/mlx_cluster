// GATv2 attention scores and their backward pass.
//
//   z[e, h, c]   = x_src[col[e], h, c] + x_dst[row[e], h, c]
//   out[e, h]    = sum_c att[h, c] * leaky_relu(z[e, h, c])
//
// row = destination node, col = source node (as in the SpMM kernels).
//
// Backward, with dz[e, h, c] = g[e, h] * att[h, c] * leaky_relu'(z):
//
//   grad_x_dst[i] = sum_{e : row[e] == i} dz[e]      (CSR, edges by dst)
//   grad_x_src[j] = sum_{e : col[e] == j} dz[e]      (transposed CSR)
//   grad_att      = sum_e g[e, h] * leaky_relu(z[e])  (per node, then summed)
//
// The backward pass has no atomics: one thread per (node, feature) loops over
// the node's edges, keeps the sum in a register and writes it once, as in
// spmm_csr. Hub nodes ("long rows", more than `long_threshold` edges) are cut
// into chunks: each chunk is reduced by its own threadgroup, and the chunk
// sums of a node are added in a fixed order. Results are deterministic.
//
// leaky_relu'(0) is the slope, as in mlx-graphs (where at z == 0 only the
// linear term of the reference contributes).
//
// Index types are template parameters, so the host passes the arrays it has
// without a conversion on every call: the edge list (row, col) as int32 or
// int64 (mlx-graphs uses int32), the edge ids of the CSR (`edge`) as uint32
// (from argsort, as coo_to_csr returns them) or int64. CSR offsets and
// neighbours are int64, as in spmm_csr.

#include <metal_stdlib>
using namespace metal;

inline float leaky(float z, float slope) {
  return z > 0.0f ? z : slope * z;
}

inline float leaky_grad(float z, float slope) {
  return z > 0.0f ? 1.0f : slope;
}

// ---------------------------------------------------------------------------
// Forward: one SIMD group per (edge, head), lanes stride over the channels,
// then simd_sum. The host dispatches a (32, H, E) grid with (32, th, tz)
// threadgroups: x is the lane, so the 32 lanes of a SIMD group share
// (head, edge) and exit together, and neither needs an integer division.
//
// CH > 0 fixes the channel count at compile time, so the channel loop is
// unrolled (the host picks it for common channel counts); CH == 0 reads
// the count from C.
// ---------------------------------------------------------------------------
template <typename I, uint CH>
[[kernel]] void gatv2_scores(
    const device I* row [[buffer(0)]],
    const device I* col [[buffer(1)]],
    const device float* x_dst [[buffer(2)]],
    const device float* x_src [[buffer(3)]],
    const device float* att [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint& H [[buffer(6)]],
    constant uint& C_runtime [[buffer(7)]],
    constant uint& E [[buffer(8)]],
    constant float& slope [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = gid.y;
  const uint e = gid.z;
  if (h >= H || e >= E) {
    return;
  }
  const uint C = CH > 0 ? CH : C_runtime;
  const ulong d = (static_cast<ulong>(row[e]) * H + h) * C;
  const ulong s = (static_cast<ulong>(col[e]) * H + h) * C;
  const ulong a = static_cast<ulong>(h) * C;
  float acc = 0.0f;
  for (uint c = lane; c < C; c += 32) {
    const float z = x_src[s + c] + x_dst[d + c];
    acc += att[a + c] * leaky(z, slope);
  }
  acc = simd_sum(acc);
  if (lane == 0) {
    out[static_cast<ulong>(e) * H + h] = acc;
  }
}

// ---------------------------------------------------------------------------
// Backward, short rows: one thread per (feature f, node r), f = h * C + c on
// the fast axis. The same kernel serves both directions:
//   dst pass: self = x_dst, other = x_src, CSR by destination, WITH_ATT
//   src pass: self = x_src, other = x_dst, transposed CSR
// nbr[k] is the other endpoint of CSR edge k and edge[k] its original id
// (the index into g). Rows with more than long_threshold edges are skipped
// and written by the long-row kernels below.
// ---------------------------------------------------------------------------
template <bool WITH_ATT, typename E>
[[kernel]] void gatv2_grad_rows(
    const device long* rowptr [[buffer(0)]],
    const device long* nbr [[buffer(1)]],
    const device E* edge [[buffer(2)]],
    const device float* x_self [[buffer(3)]],
    const device float* x_other [[buffer(4)]],
    const device float* att [[buffer(5)]],
    const device float* g [[buffer(6)]],
    device float* grad [[buffer(7)]],
    device float* att_part [[buffer(8)]],
    constant uint& H [[buffer(9)]],
    constant uint& C [[buffer(10)]],
    constant uint& N [[buffer(11)]],
    constant uint& long_threshold [[buffer(12)]],
    constant float& slope [[buffer(13)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint D = H * C;
  const uint f = gid.x;
  const uint r = gid.y;
  if (f >= D || r >= N) {
    return;
  }
  const long start = rowptr[r];
  const long end = rowptr[r + 1];
  if (end - start > static_cast<long>(long_threshold)) {
    return; // long row: written by gatv2_grad_long_reduce
  }
  const uint h = f / C;
  const float xs = x_self[static_cast<ulong>(r) * D + f];
  float acc = 0.0f;
  float acc_att = 0.0f;
  for (long k = start; k < end; ++k) {
    const float z = xs + x_other[static_cast<ulong>(nbr[k]) * D + f];
    const float gk = g[static_cast<ulong>(edge[k]) * H + h];
    acc += gk * leaky_grad(z, slope);
    if (WITH_ATT) {
      acc_att += gk * leaky(z, slope);
    }
  }
  grad[static_cast<ulong>(r) * D + f] = att[f] * acc;
  if (WITH_ATT) {
    att_part[static_cast<ulong>(r) * D + f] = acc_att;
  }
}

// ---------------------------------------------------------------------------
// Backward, long rows, phase 1: one threadgroup per (feature tile, chunk).
// Threads are (FX features) x (EY edge lanes), FX * EY = 256; each thread
// sums every EY-th edge of the chunk for one feature, then the EY partial
// sums are combined in threadgroup memory -> partials[chunk, f].
// owner[k] is the index (into rows) of the long row that chunk k belongs to.
// ---------------------------------------------------------------------------
template <bool WITH_ATT, typename E>
[[kernel]] void gatv2_grad_long_partial(
    const device long* chunk_start [[buffer(0)]],
    const device long* chunk_end [[buffer(1)]],
    const device long* owner [[buffer(2)]],
    const device long* rows [[buffer(3)]],
    const device long* nbr [[buffer(4)]],
    const device E* edge [[buffer(5)]],
    const device float* x_self [[buffer(6)]],
    const device float* x_other [[buffer(7)]],
    const device float* g [[buffer(8)]],
    device float* partials [[buffer(9)]],
    device float* att_partials [[buffer(10)]],
    constant uint& H [[buffer(11)]],
    constant uint& C [[buffer(12)]],
    constant float& slope [[buffer(13)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 tsize [[threads_per_threadgroup]]) {
  threadgroup float scratch[256];
  threadgroup float scratch_att[256];
  const uint D = H * C;
  const uint f = tg.x * tsize.x + lid.x;
  const uint k = tg.y;
  float acc = 0.0f;
  float acc_att = 0.0f;
  if (f < D) {
    const ulong r = static_cast<ulong>(rows[owner[k]]);
    const uint h = f / C;
    const float xs = x_self[r * D + f];
    const long e1 = chunk_end[k];
    for (long q = chunk_start[k] + lid.y; q < e1; q += tsize.y) {
      const float z = xs + x_other[static_cast<ulong>(nbr[q]) * D + f];
      const float gq = g[static_cast<ulong>(edge[q]) * H + h];
      acc += gq * leaky_grad(z, slope);
      if (WITH_ATT) {
        acc_att += gq * leaky(z, slope);
      }
    }
  }
  // no early return above: every thread must reach the barrier
  const uint slot = lid.y * tsize.x + lid.x;
  scratch[slot] = acc;
  if (WITH_ATT) {
    scratch_att[slot] = acc_att;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid.y == 0 && f < D) {
    float total = 0.0f;
    float total_att = 0.0f;
    for (uint j = 0; j < tsize.y; ++j) {
      total += scratch[j * tsize.x + lid.x];
      if (WITH_ATT) {
        total_att += scratch_att[j * tsize.x + lid.x];
      }
    }
    partials[static_cast<ulong>(k) * D + f] = total;
    if (WITH_ATT) {
      att_partials[static_cast<ulong>(k) * D + f] = total_att;
    }
  }
}

// ---------------------------------------------------------------------------
// Backward, long rows, phase 2: one thread per (feature, long row). Adds the
// row's chunk sums in a fixed order (deterministic) and writes the row.
// ---------------------------------------------------------------------------
template <bool WITH_ATT>
[[kernel]] void gatv2_grad_long_reduce(
    const device long* rows [[buffer(0)]],
    const device long* chunk_ptr [[buffer(1)]],
    const device float* partials [[buffer(2)]],
    const device float* att_partials [[buffer(3)]],
    const device float* att [[buffer(4)]],
    device float* grad [[buffer(5)]],
    device float* att_part [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    constant uint& L [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint f = gid.x;
  const uint l = gid.y;
  if (f >= D || l >= L) {
    return;
  }
  float total = 0.0f;
  float total_att = 0.0f;
  for (long k = chunk_ptr[l]; k < chunk_ptr[l + 1]; ++k) {
    total += partials[static_cast<ulong>(k) * D + f];
    if (WITH_ATT) {
      total_att += att_partials[static_cast<ulong>(k) * D + f];
    }
  }
  const ulong r = static_cast<ulong>(rows[l]);
  grad[r * D + f] = att[f] * total;
  if (WITH_ATT) {
    att_part[r * D + f] = total_att;
  }
}

// ---------------------------------------------------------------------------
// Fused attention, forward: scores, softmax and weighted sum in one pass.
//
// One SIMD group per (row r, head h), as in gatv2_scores, but walking the
// row's edges in CSR order. Lane l holds channels l, l + 32, ... (K of them),
// so the 32 lanes read a source row x_src[j, h, :] together (contiguous), as
// the threads of spmm_csr do. Every lane of a SIMD group shares (r, h) and the
// edge loop, so all branches and simd_sums are uniform. No atomics; each
// output is written once.
//
// Per edge: score = simd_sum(att . leaky_relu(x_src[j] + x_dst[r])), then an
// online softmax (running max m, running sum l, accumulator acc) that reuses
// the loaded source row for the weighted sum. Speed-ups over the first
// prototype:
//   - two edges per step: both rows are loaded before either is used, so the
//     two memory reads overlap, and the softmax update runs once per pair;
//   - lazy rescale: acc and l are rescaled only when the max grows (rare
//     after the first edges), saving most of one exponential per edge;
//   - base-2 exponentials (fast::exp2 on log2(e)-scaled scores);
//   - FULL (C == 32 K): no channel bounds checks.
// row_max is stored in natural-log units (as the CPU path), for the backward.
//
// HAS_SKIP: skip[e] (CSR order) leaves edge e out of the softmax (the input
// self-loops of GATv2Conv, whose scores mlx-graphs sets to -inf).
// ---------------------------------------------------------------------------
constant float kLog2e = 1.4426950408889634f;
constant float kLn2 = 0.6931471805599453f;

template <uint K, bool HAS_SKIP, bool FULL>
[[kernel]] void gatv2_attention_fwd(
    const device long* rowptr [[buffer(0)]],
    const device long* col [[buffer(1)]],
    const device float* x_dst [[buffer(2)]],
    const device float* x_src [[buffer(3)]],
    const device float* att [[buffer(4)]],
    const device bool* skip [[buffer(5)]],
    device float* out [[buffer(6)]],
    device float* row_max [[buffer(7)]],
    device float* row_sum [[buffer(8)]],
    constant uint& H [[buffer(9)]],
    constant uint& C [[buffer(10)]],
    constant uint& N [[buffer(11)]],
    constant float& slope [[buffer(12)]],
    uint3 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = gid.y;
  const uint r = gid.z;
  if (h >= H || r >= N) {
    return;
  }
  const ulong base_d = (static_cast<ulong>(r) * H + h) * C;
  const ulong base_a = static_cast<ulong>(h) * C;
  float xd[K];
  float a[K];
  float acc[K];
  for (uint k = 0; k < K; ++k) {
    const uint c = lane + 32 * k;
    const bool ok = FULL || c < C;
    xd[k] = ok ? x_dst[base_d + c] : 0.0f;
    a[k] = ok ? att[base_a + c] : 0.0f; // 0 past C: those lanes add nothing
    acc[k] = 0.0f;
  }
  // No infinities in the loop (fast-math exp2 and comparisons assume
  // finite values): `any` says whether m holds a score yet, and skipped
  // edges are tracked with flags, not -inf scores.
  bool any = false;
  float m = 0.0f; // running max of the log2-scaled scores, once `any`
  float l = 0.0f;
  const long end = rowptr[r + 1];
  for (long e = rowptr[r]; e < end; e += 2) {
    const bool has1 = e + 1 < end;
    const bool v0 = !(HAS_SKIP && skip[e]);
    const bool v1 = has1 && !(HAS_SKIP && skip[e + 1]);
    if (!v0 && !v1) {
      continue;
    }
    const ulong b0 = (static_cast<ulong>(col[e]) * H + h) * C;
    const ulong b1 = has1 ? (static_cast<ulong>(col[e + 1]) * H + h) * C : b0;
    float xs0[K];
    float xs1[K];
    for (uint k = 0; k < K; ++k) {
      const uint c = lane + 32 * k;
      const bool ok = FULL || c < C;
      xs0[k] = ok ? x_src[b0 + c] : 0.0f;
      xs1[k] = ok ? x_src[b1 + c] : 0.0f;
    }
    float p0 = 0.0f;
    float p1 = 0.0f;
    for (uint k = 0; k < K; ++k) {
      p0 += a[k] * leaky(xs0[k] + xd[k], slope);
      p1 += a[k] * leaky(xs1[k] + xd[k], slope);
    }
    const float s0 = simd_sum(p0) * kLog2e;
    const float s1 = has1 ? simd_sum(p1) * kLog2e : s0;
    const float top = v0 && v1 ? max(s0, s1) : (v0 ? s0 : s1);
    if (!any) {
      m = top;
      any = true;
    } else if (top > m) { // the max grows: rescale what was summed so far
      const float scale = fast::exp2(m - top);
      l *= scale;
      for (uint k = 0; k < K; ++k) {
        acc[k] *= scale;
      }
      m = top;
    }
    const float w0 = v0 ? fast::exp2(s0 - m) : 0.0f;
    const float w1 = v1 ? fast::exp2(s1 - m) : 0.0f;
    l += w0 + w1;
    for (uint k = 0; k < K; ++k) {
      acc[k] += w0 * xs0[k] + w1 * xs1[k];
    }
  }
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  for (uint k = 0; k < K; ++k) {
    const uint c = lane + 32 * k;
    if (FULL || c < C) {
      out[base_d + c] = acc[k] * inv;
    }
  }
  if (lane == 0) {
    row_max[static_cast<ulong>(r) * H + h] = any ? m * kLn2 : -INFINITY;
    row_sum[static_cast<ulong>(r) * H + h] = l;
  }
}

// ---------------------------------------------------------------------------
// Fused attention, backward. With w[e] the softmax weight of edge e (from the
// saved row_max m and row_sum l), G = d out and D[r, h] = G[r, h] . out[r, h]:
//
//   d x_src[j] (value path) = sum_{e: col[e] = j} w[e] G[row[e]]
//   ds[e]                   = w[e] (G[row[e]] . x_src[col[e]] - D[row[e]])
//   dz[e]                   = ds[e] att leaky_relu'(z[e])
//   d x_dst[i]              = sum_{e: row[e] = i} dz[e]
//   d x_src[j] (score path) = sum_{e: col[e] = j} dz[e]
//   d att                   = sum_e ds[e] leaky_relu(z[e])
//
// Pass A (CSR by destination, one SIMD group per (r, h)) recomputes each
// score and weight, writes d x_dst and the per-row att partial, and stores
// w and ds per CSR edge. Pass B (transposed CSR, one SIMD group per (j, h))
// sums both d x_src paths. No atomics, deterministic. Skipped edges get
// w = ds = 0, so they contribute nothing.
// ---------------------------------------------------------------------------
template <uint K, bool HAS_SKIP>
[[kernel]] void gatv2_attention_bwd_dst(
    const device long* rowptr [[buffer(0)]],
    const device long* col [[buffer(1)]],
    const device float* x_dst [[buffer(2)]],
    const device float* x_src [[buffer(3)]],
    const device float* att [[buffer(4)]],
    const device float* g [[buffer(5)]],
    const device float* row_max [[buffer(6)]],
    const device float* row_sum [[buffer(7)]],
    const device float* dot [[buffer(8)]],
    const device bool* skip [[buffer(9)]],
    device float* d_dst [[buffer(10)]],
    device float* att_part [[buffer(11)]],
    device float* w_out [[buffer(12)]],
    device float* ds_out [[buffer(13)]],
    constant uint& H [[buffer(14)]],
    constant uint& C [[buffer(15)]],
    constant uint& N [[buffer(16)]],
    constant float& slope [[buffer(17)]],
    uint3 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = gid.y;
  const uint r = gid.z;
  if (h >= H || r >= N) {
    return;
  }
  const ulong rh = static_cast<ulong>(r) * H + h;
  const ulong base_d = rh * C;
  const ulong base_a = static_cast<ulong>(h) * C;
  float xd[K];
  float a[K];
  float gr[K];
  float dd[K];
  float da[K];
  for (uint k = 0; k < K; ++k) {
    const uint c = lane + 32 * k;
    const bool ok = c < C;
    xd[k] = ok ? x_dst[base_d + c] : 0.0f;
    a[k] = ok ? att[base_a + c] : 0.0f;
    gr[k] = ok ? g[base_d + c] : 0.0f;
    dd[k] = 0.0f;
    da[k] = 0.0f;
  }
  const float m = row_max[rh];
  const float l = row_sum[rh];
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  const float D = dot[rh];
  const long end = rowptr[r + 1];
  for (long e = rowptr[r]; e < end; ++e) {
    const ulong eh = static_cast<ulong>(e) * H + h;
    if (HAS_SKIP && skip[e]) {
      if (lane == 0) {
        w_out[eh] = 0.0f;
        ds_out[eh] = 0.0f;
      }
      continue;
    }
    const ulong b = (static_cast<ulong>(col[e]) * H + h) * C;
    float xs[K];
    float sp = 0.0f;
    float gv = 0.0f;
    for (uint k = 0; k < K; ++k) {
      const uint c = lane + 32 * k;
      xs[k] = c < C ? x_src[b + c] : 0.0f;
      sp += a[k] * leaky(xs[k] + xd[k], slope);
      gv += gr[k] * xs[k];
    }
    const float score = simd_sum(sp);
    const float w = metal::precise::exp(score - m) * inv;
    const float ds = w * (simd_sum(gv) - D);
    for (uint k = 0; k < K; ++k) {
      const float z = xs[k] + xd[k];
      dd[k] += ds * a[k] * leaky_grad(z, slope);
      da[k] += ds * leaky(z, slope);
    }
    if (lane == 0) {
      w_out[eh] = w;
      ds_out[eh] = ds;
    }
  }
  for (uint k = 0; k < K; ++k) {
    const uint c = lane + 32 * k;
    if (c < C) {
      d_dst[base_d + c] = dd[k];
      att_part[base_d + c] = da[k];
    }
  }
}

template <uint K>
[[kernel]] void gatv2_attention_bwd_src(
    const device long* t_rowptr [[buffer(0)]],
    const device long* t_col [[buffer(1)]],
    const device long* t_perm [[buffer(2)]],
    const device float* x_dst [[buffer(3)]],
    const device float* x_src [[buffer(4)]],
    const device float* att [[buffer(5)]],
    const device float* g [[buffer(6)]],
    const device float* w_in [[buffer(7)]],
    const device float* ds_in [[buffer(8)]],
    device float* d_src [[buffer(9)]],
    constant uint& H [[buffer(10)]],
    constant uint& C [[buffer(11)]],
    constant uint& NS [[buffer(12)]],
    constant float& slope [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = gid.y;
  const uint j = gid.z;
  if (h >= H || j >= NS) {
    return;
  }
  const ulong base_s = (static_cast<ulong>(j) * H + h) * C;
  const ulong base_a = static_cast<ulong>(h) * C;
  float xs[K];
  float a[K];
  float acc[K];
  for (uint k = 0; k < K; ++k) {
    const uint c = lane + 32 * k;
    const bool ok = c < C;
    xs[k] = ok ? x_src[base_s + c] : 0.0f;
    a[k] = ok ? att[base_a + c] : 0.0f;
    acc[k] = 0.0f;
  }
  const long end = t_rowptr[j + 1];
  for (long t = t_rowptr[j]; t < end; ++t) {
    const ulong eh = static_cast<ulong>(t_perm[t]) * H + h; // CSR edge
    const float w = w_in[eh];
    const float ds = ds_in[eh];
    const ulong b = (static_cast<ulong>(t_col[t]) * H + h) * C; // destination
    for (uint k = 0; k < K; ++k) {
      const uint c = lane + 32 * k;
      if (c < C) {
        const float z = xs[k] + x_dst[b + c];
        acc[k] += w * g[b + c] + ds * a[k] * leaky_grad(z, slope);
      }
    }
  }
  for (uint k = 0; k < K; ++k) {
    const uint c = lane + 32 * k;
    if (c < C) {
      d_src[base_s + c] = acc[k];
    }
  }
}

#define instantiate_kernel(name, func, ...) \
  template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) \
      func<__VA_ARGS__>;

instantiate_kernel("gatv2_scores_i32_c0", gatv2_scores, int, 0)
instantiate_kernel("gatv2_scores_i32_c8", gatv2_scores, int, 8)
instantiate_kernel("gatv2_scores_i32_c16", gatv2_scores, int, 16)
instantiate_kernel("gatv2_scores_i32_c32", gatv2_scores, int, 32)
instantiate_kernel("gatv2_scores_i32_c64", gatv2_scores, int, 64)
instantiate_kernel("gatv2_scores_i32_c128", gatv2_scores, int, 128)
instantiate_kernel("gatv2_scores_i64_c0", gatv2_scores, long, 0)
instantiate_kernel("gatv2_scores_i64_c8", gatv2_scores, long, 8)
instantiate_kernel("gatv2_scores_i64_c16", gatv2_scores, long, 16)
instantiate_kernel("gatv2_scores_i64_c32", gatv2_scores, long, 32)
instantiate_kernel("gatv2_scores_i64_c64", gatv2_scores, long, 64)
instantiate_kernel("gatv2_scores_i64_c128", gatv2_scores, long, 128)
instantiate_kernel("gatv2_grad_rows_att_u32", gatv2_grad_rows, true, uint)
instantiate_kernel("gatv2_grad_rows_att_i64", gatv2_grad_rows, true, long)
instantiate_kernel("gatv2_grad_rows_u32", gatv2_grad_rows, false, uint)
instantiate_kernel("gatv2_grad_rows_i64", gatv2_grad_rows, false, long)
instantiate_kernel("gatv2_grad_long_partial_att_u32", gatv2_grad_long_partial, true, uint)
instantiate_kernel("gatv2_grad_long_partial_att_i64", gatv2_grad_long_partial, true, long)
instantiate_kernel("gatv2_grad_long_partial_u32", gatv2_grad_long_partial, false, uint)
instantiate_kernel("gatv2_grad_long_partial_i64", gatv2_grad_long_partial, false, long)
instantiate_kernel("gatv2_grad_long_reduce_att", gatv2_grad_long_reduce, true)
instantiate_kernel("gatv2_grad_long_reduce", gatv2_grad_long_reduce, false)
instantiate_kernel("gatv2_attention_fwd_k1", gatv2_attention_fwd, 1, false, false)
instantiate_kernel("gatv2_attention_fwd_k1_full", gatv2_attention_fwd, 1, false, true)
instantiate_kernel("gatv2_attention_fwd_k1_skip", gatv2_attention_fwd, 1, true, false)
instantiate_kernel("gatv2_attention_fwd_k1_full_skip", gatv2_attention_fwd, 1, true, true)
instantiate_kernel("gatv2_attention_bwd_dst_k1", gatv2_attention_bwd_dst, 1, false)
instantiate_kernel("gatv2_attention_bwd_dst_k1_skip", gatv2_attention_bwd_dst, 1, true)
instantiate_kernel("gatv2_attention_bwd_src_k1", gatv2_attention_bwd_src, 1)
instantiate_kernel("gatv2_attention_fwd_k2", gatv2_attention_fwd, 2, false, false)
instantiate_kernel("gatv2_attention_fwd_k2_full", gatv2_attention_fwd, 2, false, true)
instantiate_kernel("gatv2_attention_fwd_k2_skip", gatv2_attention_fwd, 2, true, false)
instantiate_kernel("gatv2_attention_fwd_k2_full_skip", gatv2_attention_fwd, 2, true, true)
instantiate_kernel("gatv2_attention_bwd_dst_k2", gatv2_attention_bwd_dst, 2, false)
instantiate_kernel("gatv2_attention_bwd_dst_k2_skip", gatv2_attention_bwd_dst, 2, true)
instantiate_kernel("gatv2_attention_bwd_src_k2", gatv2_attention_bwd_src, 2)
instantiate_kernel("gatv2_attention_fwd_k4", gatv2_attention_fwd, 4, false, false)
instantiate_kernel("gatv2_attention_fwd_k4_full", gatv2_attention_fwd, 4, false, true)
instantiate_kernel("gatv2_attention_fwd_k4_skip", gatv2_attention_fwd, 4, true, false)
instantiate_kernel("gatv2_attention_fwd_k4_full_skip", gatv2_attention_fwd, 4, true, true)
instantiate_kernel("gatv2_attention_bwd_dst_k4", gatv2_attention_bwd_dst, 4, false)
instantiate_kernel("gatv2_attention_bwd_dst_k4_skip", gatv2_attention_bwd_dst, 4, true)
instantiate_kernel("gatv2_attention_bwd_src_k4", gatv2_attention_bwd_src, 4)
