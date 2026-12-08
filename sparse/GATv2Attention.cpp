#include <algorithm>
#include <cmath>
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

#include "sparse/GATv2Attention.h"

namespace mlx_sparse {

namespace {

// Same helpers as SpMM.cpp and GATv2Scores.cpp (file-local there).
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

void check(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::invalid_argument("[gatv2_attention] " + msg);
  }
}

mx::array as_index(const mx::array& a, mx::StreamOrDevice s) {
  return mx::contiguous(mx::astype(a, mx::int64, s), false, s);
}
mx::array as_float(const mx::array& a, mx::StreamOrDevice s) {
  return mx::contiguous(mx::astype(a, mx::float32, s), false, s);
}

inline float leaky(float z, float slope) {
  return z > 0.0f ? z : slope * z;
}

// Channels per lane of the GPU kernel: each SIMD group (32 lanes) handles one
// (row, head), lane l holds channels l, l + 32, ... (K of them).
constexpr int kMaxChannels = 128;
uint32_t lanes_k(int C) {
  return C <= 32 ? 1 : C <= 64 ? 2 : 4;
}

} // namespace

// ---------------------------------------------------------------------------
// CPU: the same online softmax as the GPU kernel, one (row, head) at a time.
// ---------------------------------------------------------------------------

void GATv2Attention::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  auto& enc = mx::cpu::get_command_encoder(stream());
  for (const auto& in : inputs) {
    enc.set_input_array(in);
  }
  for (auto& o : outputs) {
    enc.set_output_array(o);
  }

  const int64_t N = inputs[2].shape(0);
  const int64_t H = inputs[2].shape(1);
  const int64_t C = inputs[2].shape(2);
  enc.dispatch([rowptr = inputs[0],
                col = inputs[1],
                x_dst = inputs[2],
                x_src = inputs[3],
                att = inputs[4],
                skip = has_skip_ ? std::optional<mx::array>(inputs[5])
                                 : std::nullopt,
                out_ptr = outputs[0].data<float>(),
                max_ptr = outputs[1].data<float>(),
                sum_ptr = outputs[2].data<float>(),
                N,
                H,
                C,
                slope = slope_]() {
    const int64_t* rp = rowptr.data<int64_t>();
    const int64_t* cl = col.data<int64_t>();
    const float* xd = x_dst.data<float>();
    const float* xs = x_src.data<float>();
    const float* at = att.data<float>();
    const bool* sk = skip ? skip->data<bool>() : nullptr;
    std::vector<float> acc(C);
    for (int64_t r = 0; r < N; ++r) {
      for (int64_t h = 0; h < H; ++h) {
        const float* d = xd + (r * H + h) * C;
        const float* a = at + h * C;
        std::fill(acc.begin(), acc.end(), 0.0f);
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        for (int64_t e = rp[r]; e < rp[r + 1]; ++e) {
          if (sk && sk[e]) {
            continue;
          }
          const float* src = xs + (cl[e] * H + h) * C;
          float score = 0.0f;
          for (int64_t c = 0; c < C; ++c) {
            score += a[c] * leaky(src[c] + d[c], slope);
          }
          const float m_new = std::max(m, score);
          const float scale = std::exp(m - m_new);
          const float p = std::exp(score - m_new);
          l = l * scale + p;
          for (int64_t c = 0; c < C; ++c) {
            acc[c] = acc[c] * scale + p * src[c];
          }
          m = m_new;
        }
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        float* o = out_ptr + (r * H + h) * C;
        for (int64_t c = 0; c < C; ++c) {
          o[c] = acc[c] * inv;
        }
        max_ptr[r * H + h] = m;
        sum_ptr[r * H + h] = l;
      }
    }
  });
}

// ---------------------------------------------------------------------------
// GPU: one SIMD group per (row, head), see gatv2_attention_fwd in gatv2.metal.
// ---------------------------------------------------------------------------

#ifdef _METAL_
void GATv2Attention::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  if (outputs[1].size() == 0) {
    return; // no rows or no heads
  }
  const uint32_t N = static_cast<uint32_t>(inputs[2].shape(0));
  const uint32_t H = static_cast<uint32_t>(inputs[2].shape(1));
  const uint32_t C = static_cast<uint32_t>(inputs[2].shape(2));
  const float slope = slope_;

  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto lib = d.get_library("mlx_cluster", binary_dir());
  const std::string name = "gatv2_attention_fwd_k" +
      std::to_string(lanes_k(static_cast<int>(C))) +
      (has_skip_ ? "_skip" : "");
  auto k = d.get_kernel(name, lib);
  auto& enc = mx::metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(k);
  for (int i = 0; i < 5; ++i) {
    enc.set_input_array(inputs[i], i);
  }
  // without a mask the kernel never reads buffer 5: bind any input
  enc.set_input_array(has_skip_ ? inputs[5] : inputs[0], 5);
  enc.set_output_array(outputs[0], 6);
  enc.set_output_array(outputs[1], 7);
  enc.set_output_array(outputs[2], 8);
  enc.set_bytes(H, 9);
  enc.set_bytes(C, 10);
  enc.set_bytes(N, 11);
  enc.set_bytes(slope, 12);
  // one SIMD group (32 lanes) per (head, row), 8 of them per threadgroup:
  // the heads of a row, then the next rows
  const size_t th = std::min<size_t>(H, 8);
  const size_t tz = std::max<size_t>(1, 8 / th);
  enc.dispatch_threads(MTL::Size(32, H, N), MTL::Size(32, th, tz));
}
#else
void GATv2Attention::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error("[gatv2_attention] This build has no Metal backend.");
}
#endif

std::vector<mx::array> GATv2Attention::jvp(
    const std::vector<mx::array>&,
    const std::vector<mx::array>&,
    const std::vector<int>&) {
  throw std::runtime_error("[gatv2_attention] jvp is not supported.");
}

std::vector<mx::array> GATv2Attention::vjp(
    const std::vector<mx::array>&,
    const std::vector<mx::array>&,
    const std::vector<int>&,
    const std::vector<mx::array>&) {
  throw std::runtime_error(
      "[gatv2_attention] The backward pass is not implemented yet: this is a "
      "forward-only prototype.");
}

std::pair<std::vector<mx::array>, std::vector<int>> GATv2Attention::vmap(
    const std::vector<mx::array>&,
    const std::vector<int>&) {
  throw std::runtime_error("[gatv2_attention] vmap is not supported.");
}

bool GATv2Attention::is_equivalent(const mx::Primitive& other) const {
  auto* o = dynamic_cast<const GATv2Attention*>(&other);
  return o != nullptr && o->slope_ == slope_ && o->has_skip_ == has_skip_;
}

std::vector<mx::array> gatv2_attention(
    const mx::array& rowptr,
    const mx::array& csr_col,
    const mx::array& x_dst,
    const mx::array& x_src,
    const mx::array& att,
    float negative_slope,
    const std::optional<mx::array>& skip,
    mx::StreamOrDevice s) {
  check(
      x_dst.ndim() == 3 && x_src.ndim() == 3,
      "x_dst and x_src must be 3-D [num_nodes, heads, channels].");
  check(
      x_dst.shape(1) == x_src.shape(1) && x_dst.shape(2) == x_src.shape(2),
      "x_dst and x_src must have the same number of heads and channels.");
  check(
      att.ndim() == 2 && att.shape(0) == x_dst.shape(1) &&
          att.shape(1) == x_dst.shape(2),
      "att must be [heads, channels].");
  check(
      x_dst.shape(2) <= kMaxChannels,
      "at most " + std::to_string(kMaxChannels) + " channels per head.");
  check(
      rowptr.ndim() == 1 &&
          rowptr.size() == static_cast<size_t>(x_dst.shape(0)) + 1,
      "csr.rowptr must have x_dst.shape[0] + 1 entries.");
  check(csr_col.ndim() == 1, "csr.col must be 1-D.");
  if (skip) {
    check(
        skip->ndim() == 1 && skip->size() == csr_col.size(),
        "skip must have one entry per edge.");
  }

  std::vector<mx::array> inputs = {
      as_index(rowptr, s),
      as_index(csr_col, s),
      as_float(x_dst, s),
      as_float(x_src, s),
      as_float(att, s)};
  if (skip) {
    inputs.push_back(mx::contiguous(mx::astype(*skip, mx::bool_, s), false, s));
  }
  const int N = x_dst.shape(0);
  const int H = x_dst.shape(1);
  return mx::array::make_arrays(
      {x_dst.shape(), {N, H}, {N, H}},
      {mx::float32, mx::float32, mx::float32},
      std::make_shared<GATv2Attention>(
          mx::to_stream(s), negative_slope, skip.has_value()),
      std::move(inputs));
}

} // namespace mlx_sparse
