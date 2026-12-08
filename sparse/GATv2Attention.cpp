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
inline float leaky_grad(float z, float slope) {
  return z > 0.0f ? 1.0f : slope;
}

// Channels per lane of the GPU kernels: each SIMD group (32 lanes) handles one
// (row, head), lane l holds channels l, l + 32, ... (K of them).
constexpr int kMaxChannels = 128;
uint32_t lanes_k(int C) {
  return C <= 32 ? 1 : C <= 64 ? 2 : 4;
}

// Inputs of GATv2AttentionGrad before the optional skip mask.
constexpr size_t kGradFixed = 12;

} // namespace

// ---------------------------------------------------------------------------
// Forward, CPU: the same online softmax as the GPU kernel, one (row, head) at
// a time (natural-log units).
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
// Forward, GPU: one SIMD group per (row, head), see gatv2_attention_fwd in
// gatv2.metal.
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
  const uint32_t K = lanes_k(static_cast<int>(C));

  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto lib = d.get_library("mlx_cluster", binary_dir());
  const std::string name = "gatv2_attention_fwd_k" + std::to_string(K) +
      (C == 32 * K ? "_full" : "") + (has_skip_ ? "_skip" : "");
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
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>& outputs) {
  if (!has_transpose_) {
    throw std::runtime_error(
        "[gatv2_attention] The backward pass needs the transposed CSR "
        "(coo_to_csr(..., transpose=True)).");
  }
  auto s = stream();
  const auto& x_dst = primals[2];
  const auto& x_src = primals[3];
  const auto& att = primals[4];
  const size_t E = primals[1].size();

  mx::array d_dst = mx::zeros_like(x_dst, s);
  mx::array d_src = mx::zeros_like(x_src, s);
  mx::array d_att = mx::zeros_like(att, s);
  if (E > 0 && x_dst.size() > 0) {
    // Only d out flows back: row_max and row_sum are treated as constants
    // (their cotangents, zero unless used, are ignored).
    auto g = as_float(cotangents[0], s);
    const size_t t0 = 5 + (has_skip_ ? 1 : 0);
    std::vector<mx::array> inputs = {
        primals[0],
        primals[1],
        x_dst,
        x_src,
        att,
        g,
        outputs[0],
        outputs[1],
        outputs[2],
        primals[t0],
        primals[t0 + 1],
        primals[t0 + 2]};
    if (has_skip_) {
      inputs.push_back(primals[5]);
    }
    const int H = x_dst.shape(1);
    const int K = static_cast<int>(lanes_k(x_dst.shape(2)));
    auto outs = mx::array::make_arrays(
        {x_dst.shape(),
         x_src.shape(),
         x_dst.shape(),
         {static_cast<int>(E), H},
         {static_cast<int>(E), H},
         {static_cast<int>(E), H, K}},
        {mx::float32,
         mx::float32,
         mx::float32,
         mx::float32,
         mx::float32,
         mx::uint32},
        std::make_shared<GATv2AttentionGrad>(s, slope_, has_skip_),
        std::move(inputs));
    d_dst = outs[0];
    d_src = outs[1];
    d_att = mx::sum(outs[2], 0, false, s);
  }

  std::vector<mx::array> grads;
  for (int a : argnums) {
    if (a == 2) {
      grads.push_back(d_dst);
    } else if (a == 3) {
      grads.push_back(d_src);
    } else if (a == 4) {
      grads.push_back(d_att);
    } else {
      grads.push_back(mx::zeros_like(primals[a], s)); // indices, mask
    }
  }
  return grads;
}

std::pair<std::vector<mx::array>, std::vector<int>> GATv2Attention::vmap(
    const std::vector<mx::array>&,
    const std::vector<int>&) {
  throw std::runtime_error("[gatv2_attention] vmap is not supported.");
}

bool GATv2Attention::is_equivalent(const mx::Primitive& other) const {
  auto* o = dynamic_cast<const GATv2Attention*>(&other);
  return o != nullptr && o->slope_ == slope_ && o->has_skip_ == has_skip_ &&
      o->has_transpose_ == has_transpose_;
}

// ---------------------------------------------------------------------------
// Backward, CPU: pass A over the CSR, pass B over its transpose, as the GPU.
// ---------------------------------------------------------------------------

void GATv2AttentionGrad::eval_cpu(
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
  const int64_t NS = inputs[3].shape(0);
  const int64_t H = inputs[2].shape(1);
  const int64_t C = inputs[2].shape(2);
  enc.dispatch([rowptr = inputs[0],
                col = inputs[1],
                x_dst = inputs[2],
                x_src = inputs[3],
                att = inputs[4],
                g = inputs[5],
                fwd_out = inputs[6],
                row_max = inputs[7],
                row_sum = inputs[8],
                t_rowptr = inputs[9],
                t_col = inputs[10],
                t_perm = inputs[11],
                skip = has_skip_ ? std::optional<mx::array>(inputs[kGradFixed])
                                 : std::nullopt,
                dd_ptr = outputs[0].data<float>(),
                ds_src_ptr = outputs[1].data<float>(),
                ap_ptr = outputs[2].data<float>(),
                w_ptr = outputs[3].data<float>(),
                dsc_ptr = outputs[4].data<float>(),
                sign_ptr = outputs[5].data<uint32_t>(),
                N,
                NS,
                H,
                C,
                slope = slope_]() {
    const int64_t* rp = rowptr.data<int64_t>();
    const int64_t* cl = col.data<int64_t>();
    const float* xd = x_dst.data<float>();
    const float* xs = x_src.data<float>();
    const float* at = att.data<float>();
    const float* gg = g.data<float>();
    const float* fo = fwd_out.data<float>();
    const float* mm = row_max.data<float>();
    const float* ll = row_sum.data<float>();
    const int64_t K = lanes_k(static_cast<int>(C));
    const int64_t* trp = t_rowptr.data<int64_t>();
    const int64_t* tcl = t_col.data<int64_t>();
    const int64_t* tpm = t_perm.data<int64_t>();
    const bool* sk = skip ? skip->data<bool>() : nullptr;

    // Pass A: rows (destinations).
    for (int64_t r = 0; r < N; ++r) {
      for (int64_t h = 0; h < H; ++h) {
        const int64_t rh = r * H + h;
        const float* d = xd + rh * C;
        const float* a = at + h * C;
        const float* gr = gg + rh * C;
        float* dd = dd_ptr + rh * C;
        float* ap = ap_ptr + rh * C;
        std::fill(dd, dd + C, 0.0f);
        std::fill(ap, ap + C, 0.0f);
        const float l = ll[rh];
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        float D = 0.0f;
        for (int64_t c = 0; c < C; ++c) {
          D += gr[c] * fo[rh * C + c];
        }
        for (int64_t e = rp[r]; e < rp[r + 1]; ++e) {
          const int64_t eh = e * H + h;
          const float* src = xs + (cl[e] * H + h) * C;
          // signs of z, as the GPU's simd_ballot words
          for (int64_t k = 0; k < K; ++k) {
            uint32_t bits = 0;
            for (int64_t b = 0; b < 32 && 32 * k + b < C; ++b) {
              if (src[32 * k + b] + d[32 * k + b] > 0.0f) {
                bits |= 1u << b;
              }
            }
            sign_ptr[eh * K + k] = bits;
          }
          if (sk && sk[e]) {
            w_ptr[eh] = 0.0f;
            dsc_ptr[eh] = 0.0f;
            continue;
          }
          float score = 0.0f;
          float gv = 0.0f;
          for (int64_t c = 0; c < C; ++c) {
            score += a[c] * leaky(src[c] + d[c], slope);
            gv += gr[c] * src[c];
          }
          const float w = std::exp(score - mm[rh]) * inv;
          const float ds = w * (gv - D);
          for (int64_t c = 0; c < C; ++c) {
            const float z = src[c] + d[c];
            dd[c] += ds * a[c] * leaky_grad(z, slope);
            ap[c] += ds * leaky(z, slope);
          }
          w_ptr[eh] = w;
          dsc_ptr[eh] = ds;
        }
      }
    }
    // Pass B: sources, on the transposed CSR.
    for (int64_t j = 0; j < NS; ++j) {
      for (int64_t h = 0; h < H; ++h) {
        const float* src = xs + (j * H + h) * C;
        const float* a = at + h * C;
        float* out = ds_src_ptr + (j * H + h) * C;
        std::fill(out, out + C, 0.0f);
        for (int64_t t = trp[j]; t < trp[j + 1]; ++t) {
          const int64_t eh = tpm[t] * H + h;
          const float w = w_ptr[eh];
          const float ds = dsc_ptr[eh];
          const int64_t b = (tcl[t] * H + h) * C;
          const uint32_t* bits = sign_ptr + eh * K;
          for (int64_t c = 0; c < C; ++c) {
            const float lg = ((bits[c / 32] >> (c % 32)) & 1u) ? 1.0f : slope;
            out[c] += w * gg[b + c] + ds * a[c] * lg;
          }
        }
      }
    }
  });
}

#ifdef _METAL_
void GATv2AttentionGrad::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  for (auto& o : outputs) {
    o.set_data(mx::allocator::malloc(o.nbytes()));
  }
  const uint32_t N = static_cast<uint32_t>(inputs[2].shape(0));
  const uint32_t NS = static_cast<uint32_t>(inputs[3].shape(0));
  const uint32_t H = static_cast<uint32_t>(inputs[2].shape(1));
  const uint32_t C = static_cast<uint32_t>(inputs[2].shape(2));
  if (H == 0 || C == 0 || outputs[3].size() == 0) {
    return; // the vjp only builds this primitive with edges and features
  }
  const float slope = slope_;
  const uint32_t K = lanes_k(static_cast<int>(C));
  const size_t th = std::min<size_t>(H, 8);
  const size_t tz = std::max<size_t>(1, 8 / th);

  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  auto lib = d.get_library("mlx_cluster", binary_dir());
  auto& enc = mx::metal::get_command_encoder(s);

  // Pass A: one SIMD group per (head, destination).
  if (N > 0) {
    auto ka = d.get_kernel(
        "gatv2_attention_bwd_dst_k" + std::to_string(K) +
            (has_skip_ ? "_skip" : ""),
        lib);
    enc.set_compute_pipeline_state(ka);
    for (int i = 0; i < 9; ++i) {
      enc.set_input_array(inputs[i], i); // ..., g, out, row_max, row_sum
    }
    enc.set_input_array(has_skip_ ? inputs[kGradFixed] : inputs[0], 9);
    enc.set_output_array(outputs[0], 10); // d x_dst
    enc.set_output_array(outputs[2], 11); // att partials
    enc.set_output_array(outputs[3], 12); // w
    enc.set_output_array(outputs[4], 13); // ds
    enc.set_output_array(outputs[5], 14); // signs of z
    enc.set_bytes(H, 15);
    enc.set_bytes(C, 16);
    enc.set_bytes(N, 17);
    enc.set_bytes(slope, 18);
    enc.dispatch_threads(MTL::Size(32, H, N), MTL::Size(32, th, tz));
  }

  // Pass B: one SIMD group per (head, source); reads pass A's w and ds
  // (binding them as inputs inserts the barrier).
  if (NS > 0) {
    auto kb = d.get_kernel("gatv2_attention_bwd_src_k" + std::to_string(K), lib);
    enc.set_compute_pipeline_state(kb);
    enc.set_input_array(inputs[9], 0); // t_rowptr
    enc.set_input_array(inputs[10], 1); // t_col
    enc.set_input_array(inputs[11], 2); // t_perm
    enc.set_input_array(inputs[4], 3); // att
    enc.set_input_array(inputs[5], 4); // g
    enc.set_input_array(outputs[3], 5); // w
    enc.set_input_array(outputs[4], 6); // ds
    enc.set_input_array(outputs[5], 7); // signs of z
    enc.set_output_array(outputs[1], 8);
    enc.set_bytes(H, 9);
    enc.set_bytes(C, 10);
    enc.set_bytes(NS, 11);
    enc.set_bytes(slope, 12);
    enc.dispatch_threads(MTL::Size(32, H, NS), MTL::Size(32, th, tz));
  }
}
#else
void GATv2AttentionGrad::eval_gpu(
    const std::vector<mx::array>&,
    std::vector<mx::array>&) {
  throw std::runtime_error("[gatv2_attention] This build has no Metal backend.");
}
#endif

std::vector<mx::array> GATv2AttentionGrad::jvp(
    const std::vector<mx::array>&,
    const std::vector<mx::array>&,
    const std::vector<int>&) {
  throw std::runtime_error("[gatv2_attention] jvp is not supported.");
}

std::vector<mx::array> GATv2AttentionGrad::vjp(
    const std::vector<mx::array>&,
    const std::vector<mx::array>&,
    const std::vector<int>&,
    const std::vector<mx::array>&) {
  throw std::runtime_error(
      "[gatv2_attention] Second-order gradients are not supported.");
}

std::pair<std::vector<mx::array>, std::vector<int>> GATv2AttentionGrad::vmap(
    const std::vector<mx::array>&,
    const std::vector<int>&) {
  throw std::runtime_error("[gatv2_attention] vmap is not supported.");
}

bool GATv2AttentionGrad::is_equivalent(const mx::Primitive& other) const {
  auto* o = dynamic_cast<const GATv2AttentionGrad*>(&other);
  return o != nullptr && o->slope_ == slope_ && o->has_skip_ == has_skip_;
}

// ---------------------------------------------------------------------------

std::vector<mx::array> gatv2_attention(
    const mx::array& rowptr,
    const mx::array& csr_col,
    const mx::array& x_dst,
    const mx::array& x_src,
    const mx::array& att,
    float negative_slope,
    const std::optional<mx::array>& skip,
    const std::optional<mx::array>& t_rowptr,
    const std::optional<mx::array>& t_col,
    const std::optional<mx::array>& t_perm,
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
  const bool has_t = t_rowptr && t_col && t_perm;
  if (has_t) {
    check(
        t_rowptr->ndim() == 1 &&
            t_rowptr->size() == static_cast<size_t>(x_src.shape(0)) + 1,
        "csr.transpose.rowptr must have x_src.shape[0] + 1 entries.");
    check(
        t_col->size() == csr_col.size() && t_perm->size() == csr_col.size(),
        "the transposed CSR must have one entry per edge.");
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
  if (has_t) {
    inputs.push_back(as_index(*t_rowptr, s));
    inputs.push_back(as_index(*t_col, s));
    inputs.push_back(as_index(*t_perm, s));
  }
  const int N = x_dst.shape(0);
  const int H = x_dst.shape(1);
  return mx::array::make_arrays(
      {x_dst.shape(), {N, H}, {N, H}},
      {mx::float32, mx::float32, mx::float32},
      std::make_shared<GATv2Attention>(
          mx::to_stream(s), negative_slope, skip.has_value(), has_t),
      std::move(inputs));
}

} // namespace mlx_sparse
