#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

#include "community/Community.h"

namespace mlx_community {

namespace {

constexpr int kBig = std::numeric_limits<int>::max();
constexpr int kHubThreads = 256;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::invalid_argument("[louvain] " + msg);
  }
}

mx::array as_i32(const mx::array& a, mx::StreamOrDevice s) {
  return mx::contiguous(mx::astype(a, mx::int32, s), false, s);
}

mx::array as_f32(const mx::array& a, mx::StreamOrDevice s) {
  return mx::contiguous(mx::astype(a, mx::float32, s), false, s);
}

mx::array as_u32(const mx::array& a, mx::StreamOrDevice s) {
  return mx::contiguous(mx::astype(mx::reshape(a, {1}, s), mx::uint32, s), false, s);
}

mx::array as_bool(const mx::array& a, mx::StreamOrDevice s) {
  return mx::contiguous(mx::astype(a, mx::bool_, s), false, s);
}

void alloc(mx::array& a) {
  a.set_data(mx::allocator::malloc(a.nbytes()));
}

// Same hash as the Metal kernels and mlx_graphs (uint32 wraps around).
inline uint32_t tie(int c, uint32_t salt) {
  return static_cast<uint32_t>(c) * 2654435761u + salt;
}

// Proposal of node u (CPU reference of louvain_local_move / louvain_hub_move).
// `acc` is a zeroed scratch array of size n and `touched` an empty list; both
// are left as they were found.
void propose_node(
    int u,
    const int* rowptr,
    const int* col,
    const float* w,
    const int* comm,
    const float* k,
    const float* sigma,
    const int* age,
    const int* pending,
    int par,
    uint32_t salt,
    float g,
    std::vector<float>& acc,
    std::vector<int>& touched,
    int& target,
    float& slack) {
  const int begin = rowptr[u];
  const int end = rowptr[u + 1];
  const int own = comm[u];
  bool act = pending[u] != 0 || age[u] < 2;
  for (int j = begin; !act && j < end; ++j) {
    act = age[col[j]] < 2;
  }
  target = own;
  slack = 0.0f;
  if (!act) {
    return;
  }
  const float ku = k[u];
  float w_own = 0.0f;
  for (int j = begin; j < end; ++j) {
    const int v = col[j];
    if (v == u) {
      continue;
    }
    const int c = comm[v];
    if (c == own) {
      w_own += w[j];
      continue;
    }
    if (acc[c] == 0.0f) {
      touched.push_back(c); // may be pushed twice if weights cancel; harmless
    }
    acc[c] += w[j];
  }
  const float stay = w_own - g * ku * (sigma[own] - ku);
  float best = -INFINITY;
  int best_c = kBig;
  uint32_t best_h = 0xffffffffu;
  for (int c : touched) {
    if (c == best_c) {
      continue;
    }
    const float score = acc[c] - g * ku * sigma[c];
    const uint32_t h = tie(c, salt);
    if (score > best || (score == best && h < best_h)) {
      best = score;
      best_c = c;
      best_h = h;
    }
  }
  for (int c : touched) {
    acc[c] = 0.0f;
  }
  touched.clear();
  const float eps = 1e-6f * (std::fabs(stay) + 1e-6f);
  const bool side = par == 0 ? best_c < own : best_c > own;
  if (best_c != kBig && side && best > stay + eps) {
    target = best_c;
    slack = best - stay;
  }
}

#ifdef _METAL_
std::string binary_dir() {
  static std::string dir = []() {
    Dl_info info;
    if (!dladdr(reinterpret_cast<void*>(&binary_dir), &info)) {
      throw std::runtime_error("[mlx_cluster] Unable to locate binary dir.");
    }
    return std::filesystem::path(info.dli_fname).parent_path().string();
  }();
  return dir;
}

MTL::Size tg1d(MTL::ComputePipelineState* k, size_t count) {
  return MTL::Size(
      std::max<size_t>(1, std::min<size_t>(count, k->maxTotalThreadsPerThreadgroup())),
      1,
      1);
}
#endif

} // namespace

// ---------------------------------------------------------------------------
// SegmentStarts
// ---------------------------------------------------------------------------
void SegmentStarts::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  alloc(out);
  auto& enc = mx::cpu::get_command_encoder(stream());
  for (auto& in : inputs) {
    enc.set_input_array(in);
  }
  enc.set_output_array(out);
  enc.dispatch([idx = inputs[0], flag = inputs[1], out_p = out.data<int>(),
                size = size_, total = total_]() {
    const int* ip = idx.data<int>();
    const bool* fp = flag.data<bool>();
    for (int i = 0; i < size; ++i) {
      out_p[i] = total;
    }
    for (int i = 0; i < total; ++i) {
      if (fp[i]) {
        out_p[ip[i]] = i;
      }
    }
  });
}

// ---------------------------------------------------------------------------
// SegmentSum
// ---------------------------------------------------------------------------
void SegmentSum::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  alloc(out);
  auto& enc = mx::cpu::get_command_encoder(stream());
  for (auto& in : inputs) {
    enc.set_input_array(in);
  }
  enc.set_output_array(out);
  enc.dispatch([vals = inputs[0], start = inputs[1], end = inputs[2],
                out_p = out.data<float>(), size = out.size()]() {
    const float* v = vals.data<float>();
    const int* s = start.data<int>();
    const int* e = end.data<int>();
    for (size_t j = 0; j < size; ++j) {
      float acc = 0.0f;
      for (int t = s[j]; t < e[j]; ++t) {
        acc += v[t];
      }
      out_p[j] = acc;
    }
  });
}

// ---------------------------------------------------------------------------
// LouvainMove
// ---------------------------------------------------------------------------
void LouvainMove::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  auto& slack = outputs[1];
  alloc(out);
  alloc(slack);
  auto& enc = mx::cpu::get_command_encoder(stream());
  for (auto& in : inputs) {
    enc.set_input_array(in);
  }
  enc.set_output_array(out);
  enc.set_output_array(slack);
  enc.dispatch([in = inputs, out_p = out.data<int>(), slack_p = slack.data<float>(),
                n = static_cast<int>(out.size()), g = g_, hub = hub_threshold_]() {
    const int* rowptr = in[0].data<int>();
    const int* col = in[1].data<int>();
    const float* w = in[2].data<float>();
    const int* comm = in[3].data<int>();
    const float* k = in[4].data<float>();
    const float* sigma = in[5].data<float>();
    const int par = in[6].data<int>()[0];
    const int* age = in[7].data<int>();
    const int* pending = in[8].data<int>();
    const uint32_t salt = in[9].data<uint32_t>()[0];
    std::vector<float> acc(static_cast<size_t>(in[5].size()), 0.0f);
    std::vector<int> touched;
    for (int u = 0; u < n; ++u) {
      if (rowptr[u + 1] - rowptr[u] > hub) {
        out_p[u] = -2;
        slack_p[u] = 0.0f;
        continue;
      }
      propose_node(u, rowptr, col, w, comm, k, sigma, age, pending, par, salt, g,
                   acc, touched, out_p[u], slack_p[u]);
    }
  });
}

// ---------------------------------------------------------------------------
// LouvainHub
// ---------------------------------------------------------------------------
void LouvainHub::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  auto& slack = outputs[1];
  alloc(out);
  alloc(slack);
  auto& enc = mx::cpu::get_command_encoder(stream());
  for (auto& in : inputs) {
    enc.set_input_array(in);
  }
  enc.set_output_array(out);
  enc.set_output_array(slack);
  enc.dispatch([in = inputs, out_p = out.data<int>(), slack_p = slack.data<float>(),
                h = static_cast<int>(out.size()), g = g_]() {
    const int* rowptr = in[0].data<int>();
    const int* col = in[1].data<int>();
    const float* w = in[2].data<float>();
    const int* comm = in[3].data<int>();
    const float* k = in[4].data<float>();
    const float* sigma = in[5].data<float>();
    const int par = in[6].data<int>()[0];
    const int* hubs = in[7].data<int>();
    const int* age = in[10].data<int>();
    const int* pending = in[11].data<int>();
    const uint32_t salt = in[12].data<uint32_t>()[0];
    std::vector<float> acc(static_cast<size_t>(in[5].size()), 0.0f);
    std::vector<int> touched;
    for (int i = 0; i < h; ++i) {
      propose_node(hubs[i], rowptr, col, w, comm, k, sigma, age, pending, par, salt,
                   g, acc, touched, out_p[i], slack_p[i]);
    }
  });
}

// ---------------------------------------------------------------------------
// SigmaDelta
// ---------------------------------------------------------------------------
void SigmaDelta::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  alloc(out);
  auto& enc = mx::cpu::get_command_encoder(stream());
  for (auto& in : inputs) {
    enc.set_input_array(in);
  }
  enc.set_output_array(out);
  enc.dispatch([a = inputs[0], b = inputs[1], k = inputs[2],
                out_p = out.data<float>(), n = out.size()]() {
    const int* ap = a.data<int>();
    const int* bp = b.data<int>();
    const float* kp = k.data<float>();
    for (size_t i = 0; i < n; ++i) {
      out_p[i] = 0.0f;
    }
    for (size_t i = 0; i < n; ++i) {
      if (ap[i] != bp[i]) {
        out_p[bp[i]] += kp[i];
        out_p[ap[i]] -= kp[i];
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Metal
// ---------------------------------------------------------------------------
#ifdef _METAL_

void SegmentStarts::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  alloc(out);
  if (out.size() == 0) {
    return;
  }
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto lib = d.get_library("mlx_cluster", binary_dir());
  auto& enc = mx::metal::get_command_encoder(s);

  const uint32_t size = static_cast<uint32_t>(size_);
  const uint32_t total = static_cast<uint32_t>(total_);
  auto fk = d.get_kernel("louvain_fill_i32", lib);
  enc.set_compute_pipeline_state(fk);
  enc.set_output_array(out, 0);
  enc.set_bytes(total_, 1);
  enc.set_bytes(size, 2);
  enc.dispatch_threads(MTL::Size(size, 1, 1), tg1d(fk, size));
  if (total == 0) {
    return;
  }
  auto kk = d.get_kernel("louvain_segment_starts", lib);
  enc.set_compute_pipeline_state(kk);
  enc.set_input_array(inputs[0], 0);
  enc.set_input_array(inputs[1], 1);
  enc.set_output_array(out, 2);
  enc.set_bytes(total, 3);
  enc.dispatch_threads(MTL::Size(total, 1, 1), tg1d(kk, total));
}

void SegmentSum::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  alloc(out);
  if (out.size() == 0) {
    return;
  }
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto lib = d.get_library("mlx_cluster", binary_dir());
  auto& enc = mx::metal::get_command_encoder(s);
  const uint32_t size = static_cast<uint32_t>(out.size());
  auto kk = d.get_kernel("louvain_segment_sum", lib);
  enc.set_compute_pipeline_state(kk);
  enc.set_input_array(inputs[0], 0);
  enc.set_input_array(inputs[1], 1);
  enc.set_input_array(inputs[2], 2);
  enc.set_output_array(out, 3);
  enc.set_bytes(size, 4);
  enc.dispatch_threads(MTL::Size(size, 1, 1), tg1d(kk, size));
}

void LouvainMove::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  auto& slack = outputs[1];
  alloc(out);
  alloc(slack);
  if (out.size() == 0) {
    return;
  }
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto lib = d.get_library("mlx_cluster", binary_dir());
  auto& enc = mx::metal::get_command_encoder(s);
  const uint32_t n = static_cast<uint32_t>(out.size());
  auto kk = d.get_kernel("louvain_local_move", lib);
  enc.set_compute_pipeline_state(kk);
  for (int i = 0; i < 10; ++i) {
    enc.set_input_array(inputs[i], i);
  }
  enc.set_output_array(out, 10);
  enc.set_output_array(slack, 11);
  enc.set_bytes(g_, 12);
  enc.set_bytes(hub_threshold_, 13);
  enc.set_bytes(n, 14);
  // one SIMD group per node; 256 = 8 nodes per threadgroup
  enc.dispatch_threads(MTL::Size(size_t(n) * 32, 1, 1), MTL::Size(256, 1, 1));
}

void LouvainHub::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  auto& slack = outputs[1];
  alloc(out);
  alloc(slack);
  if (out.size() == 0) {
    return;
  }
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto lib = d.get_library("mlx_cluster", binary_dir());
  auto& enc = mx::metal::get_command_encoder(s);

  // device hash tables for hubs that overflow the threadgroup table; the
  // kernel clears its own part before use
  const int total = std::max(scratch_total_, 1);
  mx::array skeys({total}, mx::int32, nullptr, {});
  mx::array svals({total}, mx::uint32, nullptr, {});
  alloc(skeys);
  alloc(svals);
  enc.add_temporary(skeys);
  enc.add_temporary(svals);

  const size_t h = out.size();
  auto kk = d.get_kernel("louvain_hub_move_" + std::to_string(tg_slots_), lib);
  enc.set_compute_pipeline_state(kk);
  for (int i = 0; i < 13; ++i) {
    enc.set_input_array(inputs[i], i);
  }
  enc.set_output_array(out, 13);
  enc.set_output_array(slack, 14);
  enc.set_output_array(skeys, 15);
  enc.set_output_array(svals, 16);
  enc.set_bytes(g_, 17);
  enc.dispatch_threadgroups(MTL::Size(h, 1, 1), MTL::Size(kHubThreads, 1, 1));
}

void SigmaDelta::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  auto& out = outputs[0];
  alloc(out);
  if (out.size() == 0) {
    return;
  }
  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto lib = d.get_library("mlx_cluster", binary_dir());
  auto& enc = mx::metal::get_command_encoder(s);
  const uint32_t n = static_cast<uint32_t>(out.size());
  auto zk = d.get_kernel("louvain_zero_f32", lib);
  enc.set_compute_pipeline_state(zk);
  enc.set_output_array(out, 0);
  enc.set_bytes(n, 1);
  enc.dispatch_threads(MTL::Size(n, 1, 1), tg1d(zk, n));
  auto kk = d.get_kernel("louvain_sigma_delta", lib);
  enc.set_compute_pipeline_state(kk);
  enc.set_input_array(inputs[0], 0);
  enc.set_input_array(inputs[1], 1);
  enc.set_input_array(inputs[2], 2);
  enc.set_output_array(out, 3);
  enc.set_bytes(n, 4);
  enc.dispatch_threads(MTL::Size(n, 1, 1), tg1d(kk, n));
}

#else

#define NO_METAL(cls)                                                    \
  void cls::eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) { \
    throw std::runtime_error("[louvain] This build has no Metal backend."); \
  }
NO_METAL(SegmentStarts)
NO_METAL(SegmentSum)
NO_METAL(LouvainMove)
NO_METAL(LouvainHub)
NO_METAL(SigmaDelta)
#undef NO_METAL

#endif

// ---------------------------------------------------------------------------
// Ops
// ---------------------------------------------------------------------------
mx::array segment_starts(
    const mx::array& idx,
    const mx::array& flag,
    int size,
    int total,
    mx::StreamOrDevice s) {
  check(idx.ndim() == 1 && flag.ndim() == 1, "idx and flag must be 1-D.");
  check(static_cast<int>(idx.size()) >= total && static_cast<int>(flag.size()) >= total,
        "idx and flag need at least `total` entries.");
  check(size >= 0 && total >= 0, "size and total must be non-negative.");
  return mx::array(
      {size},
      mx::int32,
      std::make_shared<SegmentStarts>(mx::to_stream(s), size, total),
      {as_i32(idx, s), as_bool(flag, s)});
}

mx::array segment_sum(
    const mx::array& vals,
    const mx::array& start,
    const mx::array& end,
    mx::StreamOrDevice s) {
  check(vals.ndim() == 1 && start.ndim() == 1 && end.ndim() == 1,
        "vals, start and end must be 1-D.");
  check(start.size() == end.size(), "start and end must have the same size.");
  return mx::array(
      {static_cast<int>(start.size())},
      mx::float32,
      std::make_shared<SegmentSum>(mx::to_stream(s)),
      {as_f32(vals, s), as_i32(start, s), as_i32(end, s)});
}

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
    mx::StreamOrDevice s) {
  const int n = static_cast<int>(comm.size());
  check(rowptr.ndim() == 1 && static_cast<int>(rowptr.size()) == n + 1,
        "rowptr must have num_nodes + 1 entries.");
  check(col.size() == w.size(), "col and w must have one entry per arc.");
  check(static_cast<int>(k.size()) == n && static_cast<int>(age.size()) == n &&
            static_cast<int>(pending.size()) == n,
        "k, age and pending must have one entry per node.");
  check(static_cast<int>(sigma.size()) >= n, "sigma needs an entry per community id.");
  check(parity.size() == 1 && salt.size() == 1, "parity and salt must be scalars.");
  return mx::array::make_arrays(
      {{n}, {n}},
      {mx::int32, mx::float32},
      std::make_shared<LouvainMove>(mx::to_stream(s), g, hub_threshold),
      {as_i32(rowptr, s), as_i32(col, s), as_f32(w, s), as_i32(comm, s),
       as_f32(k, s), as_f32(sigma, s), as_i32(mx::reshape(parity, {1}, s), s),
       as_i32(age, s), as_i32(pending, s), as_u32(salt, s)});
}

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
    int tg_slots,
    mx::StreamOrDevice s) {
  const int n = static_cast<int>(comm.size());
  const int h = static_cast<int>(hub_nodes.size());
  check(tg_slots == 2048 || tg_slots == 8, "tg_slots must be 2048 or 8.");
  check(static_cast<int>(rowptr.size()) == n + 1, "rowptr must have num_nodes + 1 entries.");
  check(static_cast<int>(hub_off.size()) == h && static_cast<int>(hub_size.size()) == h,
        "hub_off and hub_size must have one entry per hub.");
  check(static_cast<int>(age.size()) == n && static_cast<int>(pending.size()) == n,
        "age and pending must have one entry per node.");
  check(parity.size() == 1 && salt.size() == 1, "parity and salt must be scalars.");
  check(scratch_total >= 0, "scratch_total must be non-negative.");
  return mx::array::make_arrays(
      {{h}, {h}},
      {mx::int32, mx::float32},
      std::make_shared<LouvainHub>(mx::to_stream(s), g, tg_slots, scratch_total),
      {as_i32(rowptr, s), as_i32(col, s), as_f32(w, s), as_i32(comm, s),
       as_f32(k, s), as_f32(sigma, s), as_i32(mx::reshape(parity, {1}, s), s),
       as_i32(hub_nodes, s), as_i32(hub_off, s), as_i32(hub_size, s),
       as_i32(age, s), as_i32(pending, s), as_u32(salt, s)});
}

mx::array sigma_delta(
    const mx::array& old_comm,
    const mx::array& new_comm,
    const mx::array& k,
    mx::StreamOrDevice s) {
  check(old_comm.size() == new_comm.size() && old_comm.size() == k.size(),
        "old_comm, new_comm and k must have the same size.");
  return mx::array(
      {static_cast<int>(k.size())},
      mx::float32,
      std::make_shared<SigmaDelta>(mx::to_stream(s)),
      {as_i32(old_comm, s), as_i32(new_comm, s), as_f32(k, s)});
}

} // namespace mlx_community
