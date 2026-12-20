#pragma once

#include <optional>

#include <mlx/array.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>

namespace mx = mlx::core;

namespace mlx_sparse {

/**
 * Fused GATv2 attention: scores, softmax over each destination's incoming
 * edges, and the weighted sum of source features, in one pass over the CSR.
 *
 *   s[e, h]    = sum_c att[h, c] * leaky_relu(x_src[col[e], h, c]
 *                                             + x_dst[row[e], h, c])
 *   w[e, h]    = softmax of s[:, h] over the edges of row[e]
 *   out[i, h]  = sum_{e : row[e] == i} w[e, h] * x_src[col[e], h, :]
 *
 * It equals gatv2_scores, then a segment softmax, then spmm_csr per head,
 * without writing the [E, H] scores or weights, and reading each source row
 * once.
 *
 * Inputs (in order):
 *   0: rowptr   int64 [num_dst + 1]  edges grouped by destination (CSR)
 *   1: col      int64 [E]            source node of each CSR edge
 *   2: x_dst    float32 [num_dst, H, C]
 *   3: x_src    float32 [num_src, H, C]
 *   4: att      float32 [H, C]
 *   then, with has_skip:
 *      skip     bool [E], in CSR order: edges left out of the softmax
 *   then, with has_transpose (needed by the backward pass):
 *      t_rowptr int64 [num_src + 1]  edges grouped by source
 *      t_col    int64 [E]            destination of each transposed edge
 *      t_perm   int64 [E]            CSR edge of each transposed edge
 *
 * Outputs:
 *   0: out      float32 [num_dst, H, C]  (zero for rows without edges)
 *   1: row_max  float32 [num_dst, H]     softmax statistics (natural log
 *   2: row_sum  float32 [num_dst, H]     units; -inf / 0 when empty)
 *
 * Differentiable w.r.t. x_dst, x_src and att (needs has_transpose); the
 * statistics are treated as constants. The backward pass is
 * GATv2AttentionGrad: no atomics, no [E, H, C] array.
 */
class GATv2Attention : public mx::Primitive {
 public:
  GATv2Attention(
      mx::Stream stream,
      float slope,
      bool has_skip,
      bool has_transpose)
      : mx::Primitive(stream),
        slope_(slope),
        has_skip_(has_skip),
        has_transpose_(has_transpose) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::array> jvp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& tangents,
      const std::vector<int>& argnums) override;

  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;

  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>& inputs,
      const std::vector<int>& axes) override;

  const char* name() const override {
    return "GATv2Attention";
  }

  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float slope_;
  bool has_skip_;
  bool has_transpose_;
};

/**
 * Backward of GATv2Attention.
 *
 * Inputs: rowptr, col, x_dst, x_src, att, g (d out), out, row_max, row_sum,
 * t_rowptr, t_col, t_perm, then skip with has_skip.
 *
 * Outputs: d x_dst [num_dst, H, C], d x_src [num_src, H, C], att_part
 * [num_dst, H, C] (d att = att_part summed over rows), then scratch read by
 * the second pass: the softmax weight and score gradient of every CSR edge,
 * [E, H] each, and the signs of z, uint32 [E, H, K] (bit b of word k: channel
 * 32 k + b is positive; K = ceil(C / 32)).
 */
class GATv2AttentionGrad : public mx::Primitive {
 public:
  GATv2AttentionGrad(mx::Stream stream, float slope, bool has_skip)
      : mx::Primitive(stream), slope_(slope), has_skip_(has_skip) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;
  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override;

  std::vector<mx::array> jvp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& tangents,
      const std::vector<int>& argnums) override;

  std::vector<mx::array> vjp(
      const std::vector<mx::array>& primals,
      const std::vector<mx::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mx::array>& outputs) override;

  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>& inputs,
      const std::vector<int>& axes) override;

  const char* name() const override {
    return "GATv2AttentionGrad";
  }

  bool is_equivalent(const mx::Primitive& other) const override;

 private:
  float slope_;
  bool has_skip_;
};

/**
 * Fused GATv2 attention (see GATv2Attention). Returns {out, row_max,
 * row_sum}. rowptr / csr_col are the CSR of the edges grouped by destination
 * and t_rowptr / t_col / t_perm its transpose (mlx_cluster.coo_to_csr);
 * skip, if given, is in CSR order. Without the transpose the result is not
 * differentiable.
 */
std::vector<mx::array> gatv2_attention(
    const mx::array& rowptr,
    const mx::array& csr_col,
    const mx::array& x_dst,
    const mx::array& x_src,
    const mx::array& att,
    float negative_slope = 0.2f,
    const std::optional<mx::array>& skip = std::nullopt,
    const std::optional<mx::array>& t_rowptr = std::nullopt,
    const std::optional<mx::array>& t_col = std::nullopt,
    const std::optional<mx::array>& t_perm = std::nullopt,
    mx::StreamOrDevice s = {});

} // namespace mlx_sparse
