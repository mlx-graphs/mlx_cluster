#include <optional>
#include <nanobind/nanobind.h>
#include <nanobind/stl/variant.h>
#include <random_walks/RandomWalk.h>
#include <random_walks/BiasedRandomWalk.h>
#include <random_walks/MetaPathRandomWalk.h>
#include <random_walks/rng.h>
#include <nanobind/stl/vector.h>
#include <random_walks/NeighborSample.h>
#include <sampling/HeteroNeighborSample.h>
#include <sampling/TemporalNeighborSample.h>
#include <sparse/SpMM.h>
#include <sparse/GATv2Scores.h>
#include <community/Community.h>
#include <sparse/GATv2Attention.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/ndarray.h>
namespace nb = nanobind;
using namespace nb::literals;
using namespace mlx::core;

namespace {
mlx_sparse::SpMMReduce parse_reduce(const std::string& r) {
  if (r == "sum") {
    return mlx_sparse::SpMMReduce::Sum;
  }
  if (r == "max") {
    return mlx_sparse::SpMMReduce::Max;
  }
  if (r == "min") {
    return mlx_sparse::SpMMReduce::Min;
  }
  throw std::invalid_argument(
      "[spmm] reduce must be 'sum', 'max' or 'min', got '" + r + "'.");
}
using Int64Vector =
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using TimeVector = nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// A NumPy array that takes ownership of `v` (no copy).
nb::ndarray<nb::numpy, int64_t, nb::ndim<1>> to_numpy(std::vector<int64_t>&& v) {
  auto* owned = new std::vector<int64_t>(std::move(v));
  nb::capsule owner(owned, [](void* p) noexcept {
    delete static_cast<std::vector<int64_t>*>(p);
  });
  size_t shape[1] = {owned->size()};
  return nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(
      owned->data(), 1, shape, owner);
}
} // namespace

// spatial/SpatialBindings.cpp
void register_spatial(nb::module_& m);

NB_MODULE(_ext, m){
    register_spatial(m);

    m.def(
      "random_walk",
      [](const mx::array& rowptr,
        const mx::array& col,
        const mx::array& start,
        const mx::array& rand,
        int  walk_length,
        nb::object stream = nb::none()) {

          // call the real C++ implementation
          auto outs = mlx_random_walk::random_walk(
              rowptr, col, start, rand, walk_length,
              stream.is_none() ? mx::StreamOrDevice{}
                              : nb::cast<mx::StreamOrDevice>(stream));

          // vector -> tuple (move avoids a copy)
          return nb::make_tuple(std::move(outs[0]), std::move(outs[1]));
      },
      "rowptr"_a, "col"_a, "start"_a, "rand"_a, "walk_length"_a,
      nb::kw_only(), "stream"_a = nb::none(),
      R"(
          Uniform random walks.

          Args:
            rowptr (mlx.core.array): rowptr of graph in csr format.
            col (mlx.core.array): edges(col) in csr format.
            start_indices (mlx.core.array): starting nodes of graph from which 
                            sampling will be performed.
            random_values (mlx.core.array): random values (between 0 to 1)
            walk_length (int) : walk length of random graph

          Returns:
              tuple (mlx.core.array, mlx.core.array)
      )",
      nb::rv_policy::move);

      m.def(
        "rejection_sampling",
        [](const mx::array& rowptr,
          const mx::array& col,
          const mx::array& start,
          int walk_length,
          double p,
          double q,
          nb::object key,
          int max_attempts,
          nb::object stream
        ){
          // Without an explicit key, draw one from Python's mx.random so
          // mx.random.seed(...) makes walks reproducible (MLX's Python RNG
          // state is separate from the C++ global key sequence). randint is
          // float-based and only exact to 24 bits, so build the 64-bit key
          // from four 16-bit draws.
          mx::array k = key.is_none() ? mx::array(0u) : nb::cast<mx::array>(key);
          if (key.is_none()) {
            auto core = nb::module_::import_("mlx.core");
            auto r = nb::cast<mx::array>(core.attr("random").attr("randint")(
                0, 1 << 16, nb::make_tuple(4), core.attr("uint32")));
            k = mx::bitwise_or(
                mx::left_shift(mx::slice(r, {0}, {2}), mx::array(16u)),
                mx::slice(r, {2}, {4}));
          }
          auto outs = mlx_biased_random_walk::rejection_sampling(
            rowptr, col, start, walk_length, p, q, k, max_attempts,
            stream.is_none() ? mx::StreamOrDevice{}
                              : nb::cast<mx::StreamOrDevice>(stream));
          return nb::make_tuple(std::move(outs[0]), std::move(outs[1]));
        },
        "rowptr"_a,
        "col"_a,
        "start"_a,
        "walk_length"_a,
        "p"_a,
        "q"_a,
        nb::kw_only(),
        "key"_a = nb::none(),
        "max_attempts"_a = 1000,
        "stream"_a = nb::none(),
      R"(
        node2vec biased random walks (rejection sampling).

        Having moved ``t -> v``, the next node ``x`` is a neighbor of ``v``
        chosen with weight ``1/p`` if ``x == t``, ``1`` if ``x`` is a
        neighbor of ``t``, and ``1/q`` otherwise. A node without neighbors
        keeps the walk in place (edge id ``-1``).

        Random numbers are generated inside the kernel from a counter-based
        generator seeded by ``key``, so the CPU and GPU produce identical
        walks for the same key.

        Args:
            rowptr (mlx.core.array): CSR row pointers (int64).
            col (mlx.core.array): CSR column indices (int64).
            start (mlx.core.array): Start nodes (int64).
            walk_length (int): Number of steps per walk.
            p (float): Return parameter; larger values make returning to
                the previous node less likely.
            q (float): In-out parameter; ``q > 1`` keeps walks local
                (BFS-like), ``q < 1`` pushes them outward (DFS-like).
            key (mlx.core.array, optional): uint32 key with 2 elements,
                e.g. ``mx.random.key(0)``. If omitted, one is drawn from
                MLX's global RNG, so ``mx.random.seed`` makes walks
                reproducible.
            max_attempts (int): Rejection-sampling cap per step. After this
                many rejections the last candidate is accepted. Default 1000.
            stream (mlx.core.Stream | mlx.core.Device, optional): Where to
                run (``mx.cpu`` or ``mx.gpu``).

        Returns:
            tuple (mlx.core.array, mlx.core.array): ``(nodes, edges)`` of
            shapes ``[len(start), walk_length + 1]`` and
            ``[len(start), walk_length]``, both int64.
      )",
      nb::rv_policy::move);

      m.def(
        "_threefry2x32",
        [](uint32_t k0, uint32_t k1, uint32_t c0, uint32_t c1) {
          auto out = mlxc_threefry2x32(k0, k1, c0, c1);
          return nb::make_tuple(out.x0, out.x1);
        },
        "k0"_a, "k1"_a, "c0"_a, "c1"_a,
        "Internal: the counter-based RNG used by the walk kernels (for tests).");

      m.def(
        "neighbor_sample",
        [](const mx::array& colptr,
           const mx::array& row,
           const mx::array& input_node,
           const std::vector<int64_t>& num_neighbors,
           bool replace = false,
           bool directed = true) {
            
            // Call your C++ function
            auto result = neighbor_sample(colptr, row, input_node, num_neighbors, replace, directed);
            
            // Convert std::tuple to nanobind tuple with move semantics
            return nb::make_tuple(
                std::move(std::get<0>(result)),  // samples
                std::move(std::get<1>(result)),  // rows
                std::move(std::get<2>(result)),  // cols
                std::move(std::get<3>(result))   // edges
            );
        },
        "colptr"_a,
        "row"_a, 
        "input_node"_a,
        "num_neighbors"_a,
        "replace"_a = false,
        "directed"_a = true,
        R"(
            Simple neighbor sampling without primitives.
            
            Args:
                colptr (mlx.core.array): Column pointers (CSC format)
                row (mlx.core.array): Row indices (CSC format)  
                input_node (mlx.core.array): Input nodes to sample from
                num_neighbors (list[int]): List containing how many neighbors to sample in each hop
                replace (bool): Sample with replacement (Default to False)
                directed (bool): Directed graph (Default to True)
                
            Returns:
                tuple (mlx.core.array, mlx.core.array, mlx.core.array, mlx.core.array): (samples, rows, cols, edges)
        )",
        nb::rv_policy::move  // Add this return value policy
    );
  

    m.def(
        "_metapath_random_walk",
        [](const mx::array& rowptr,
           const mx::array& col,
           const mx::array& rowptr_off,
           const mx::array& col_off,
           const mx::array& step_rel,
           const mx::array& start,
           const mx::array& rand,
           int walk_length,
           nb::object stream) {
          auto outs = mlx_metapath_walk::metapath_random_walk(
              rowptr, col, rowptr_off, col_off, step_rel, start, rand,
              walk_length,
              stream.is_none() ? mx::StreamOrDevice{}
                               : nb::cast<mx::StreamOrDevice>(stream));
          return nb::make_tuple(std::move(outs[0]), std::move(outs[1]));
        },
        "rowptr"_a, "col"_a, "rowptr_off"_a, "col_off"_a, "step_rel"_a,
        "start"_a, "rand"_a, "walk_length"_a,
        nb::kw_only(), "stream"_a = nb::none(),
        R"(
            Low-level meta-path random walk on concatenated per-relation
            CSRs. Prefer :func:`mlx_cluster.metapath_random_walk`.

            Returns:
                tuple (mlx.core.array, mlx.core.array): (nodes, edges), with
                -1 marking steps after a walk hit a dead end.
        )",
        nb::rv_policy::move);

    m.def(
        "hetero_neighbor_sample",
        [](const std::vector<std::string>& node_types,
           const std::vector<mlx_cluster::EdgeType>& edge_types,
           const std::unordered_map<std::string, mx::array>& colptr_dict,
           const std::unordered_map<std::string, mx::array>& row_dict,
           const std::unordered_map<std::string, mx::array>& seed_dict,
           const std::unordered_map<std::string, std::vector<int64_t>>& num_neighbors_dict,
           const std::unordered_map<std::string, int64_t>& num_nodes_dict,
           bool replace,
           bool directed,
           uint64_t seed) {
            mlx_cluster::HeteroSampleOutput out;
            {
                // Sampling is pure C++; let other Python threads (e.g. a
                // training loop) run meanwhile.
                nb::gil_scoped_release release;
                out = mlx_cluster::hetero_neighbor_sample(
                    node_types, edge_types, colptr_dict, row_dict, seed_dict,
                    num_neighbors_dict, num_nodes_dict, replace, directed, seed);
            }
            return nb::make_tuple(
                std::move(out.node_id),
                std::move(out.row),
                std::move(out.col),
                std::move(out.edge_id),
                std::move(out.num_sampled_nodes),
                std::move(out.num_sampled_edges));
        },
        "node_types"_a,
        "edge_types"_a,
        "colptr_dict"_a,
        "row_dict"_a,
        "seed_dict"_a,
        "num_neighbors_dict"_a,
        "num_nodes_dict"_a,
        "replace"_a,
        "directed"_a,
        "seed"_a,
        R"(
            Low-level heterogeneous neighbor sampling. Prefer
            :func:`mlx_cluster.hetero_neighbor_sample`, which accepts
            ``(src, rel, dst)`` tuple keys and fills in defaults.

            Edge types are keyed by ``"src__rel__dst"`` strings here.

            Returns:
                tuple of dicts: (node_id, row, col, edge_id,
                num_sampled_nodes, num_sampled_edges)
        )");

    m.def(
        "_temporal_neighbor_sample",
        [](Int64Vector colptr,
           Int64Vector row,
           Int64Vector seeds,
           const std::vector<int64_t>& num_neighbors,
           std::optional<TimeVector> seed_time,
           std::optional<TimeVector> csc_time,
           bool replace,
           const std::string& temporal_strategy,
           uint64_t seed) {
            if (temporal_strategy != "uniform" && temporal_strategy != "last") {
                throw std::invalid_argument(
                    "temporal_strategy must be 'uniform' or 'last', got '" +
                    temporal_strategy + "'");
            }
            if (colptr.shape(0) == 0) {
                throw std::invalid_argument("colptr must have at least one entry");
            }
            const bool temporal = seed_time.has_value() && csc_time.has_value();
            const bool is_float =
                temporal && seed_time->dtype() == nb::dtype<double>();
            if (temporal) {
                const auto dt = seed_time->dtype();
                if (csc_time->dtype() != dt ||
                    (dt != nb::dtype<double>() && dt != nb::dtype<int64_t>())) {
                    throw std::invalid_argument(
                        "seed_time and csc_time must both be int64 or both float64");
                }
                if (static_cast<int64_t>(seed_time->shape(0)) !=
                    static_cast<int64_t>(seeds.shape(0))) {
                    throw std::invalid_argument(
                        "seed_time must have one entry per seed");
                }
                if (csc_time->shape(0) != row.shape(0)) {
                    throw std::invalid_argument(
                        "csc_time must have one entry per CSC entry (row)");
                }
            }
            const int64_t num_nodes = static_cast<int64_t>(colptr.shape(0)) - 1;
            const int64_t num_entries = static_cast<int64_t>(row.shape(0));
            const int64_t num_seeds = static_cast<int64_t>(seeds.shape(0));
            const bool last = temporal_strategy == "last";

            mlx_cluster::TemporalSampleOutput out;
            {
                // Pure C++ on host memory: let other Python threads (e.g. a
                // training loop) run meanwhile.
                nb::gil_scoped_release release;
                if (!temporal) {
                    out = mlx_cluster::temporal_neighbor_sample<int64_t>(
                        colptr.data(), num_nodes, row.data(), num_entries,
                        seeds.data(), num_seeds, num_neighbors, nullptr,
                        nullptr, replace, last, seed);
                } else if (is_float) {
                    out = mlx_cluster::temporal_neighbor_sample<double>(
                        colptr.data(), num_nodes, row.data(), num_entries,
                        seeds.data(), num_seeds, num_neighbors,
                        static_cast<const double*>(seed_time->data()),
                        static_cast<const double*>(csc_time->data()), replace,
                        last, seed);
                } else {
                    out = mlx_cluster::temporal_neighbor_sample<int64_t>(
                        colptr.data(), num_nodes, row.data(), num_entries,
                        seeds.data(), num_seeds, num_neighbors,
                        static_cast<const int64_t*>(seed_time->data()),
                        static_cast<const int64_t*>(csc_time->data()), replace,
                        last, seed);
                }
            }
            return nb::make_tuple(
                to_numpy(std::move(out.node)),
                to_numpy(std::move(out.batch)),
                to_numpy(std::move(out.row)),
                to_numpy(std::move(out.col)),
                to_numpy(std::move(out.edge)),
                std::move(out.num_sampled_nodes),
                std::move(out.num_sampled_edges));
        },
        "colptr"_a,
        "row"_a,
        "seeds"_a,
        "num_neighbors"_a,
        "seed_time"_a.none(),
        "csc_time"_a.none(),
        "replace"_a,
        "temporal_strategy"_a,
        "seed"_a,
        R"(
            Low-level disjoint / temporal neighbor sampling on NumPy arrays.
            Prefer :func:`mlx_cluster.temporal_neighbor_sample`, which
            converts its inputs and fills in defaults.

            Returns:
                tuple: (node, batch, row, col, edge, num_sampled_nodes,
                num_sampled_edges), the first five as int64 NumPy arrays.
        )");

    m.def(
        "_spmm_coo",
        [](const mx::array& row,
           const mx::array& col,
           const mx::array& x,
           int num_rows,
           std::optional<mx::array> values,
           const std::string& reduce,
           nb::object stream) {
          return mlx_sparse::spmm_coo(
              row, col, x, values, num_rows, parse_reduce(reduce),
              stream.is_none() ? mx::StreamOrDevice{}
                               : nb::cast<mx::StreamOrDevice>(stream));
        },
        "row"_a, "col"_a, "x"_a, "num_rows"_a, "values"_a = nb::none(),
        nb::kw_only(), "reduce"_a = "sum", "stream"_a = nb::none(),
        R"(
            Low-level COO SpMM. Prefer :func:`mlx_cluster.spmm_coo`.

            ``out[row[e]] += values[e] * x[col[e]]``
        )");

    m.def(
        "_spmm_csr",
        [](const mx::array& rowptr,
           const mx::array& col,
           const mx::array& x,
           std::optional<mx::array> values,
           std::optional<mx::array> long_rows,
           std::optional<mx::array> chunk_ptr,
           std::optional<mx::array> chunk_start,
           std::optional<mx::array> chunk_end,
           int long_row_threshold,
           std::optional<mx::array> t_rowptr,
           std::optional<mx::array> t_col,
           std::optional<mx::array> t_perm,
           std::optional<mx::array> t_long_rows,
           std::optional<mx::array> t_chunk_ptr,
           std::optional<mx::array> t_chunk_start,
           std::optional<mx::array> t_chunk_end,
           int t_long_row_threshold,
           const std::string& reduce,
           nb::object stream) {
          auto make_long = [](auto& rows, auto& ptr, auto& start, auto& end,
                              int threshold)
              -> std::optional<mlx_sparse::LongRows> {
            if (!rows) {
              return std::nullopt;
            }
            if (!ptr || !start || !end) {
              throw std::invalid_argument(
                  "[spmm] long_rows needs chunk_ptr, chunk_start and chunk_end.");
            }
            return mlx_sparse::LongRows{*rows, *ptr, *start, *end, threshold};
          };
          auto lng = make_long(
              long_rows, chunk_ptr, chunk_start, chunk_end, long_row_threshold);
          std::optional<mlx_sparse::CSRTranspose> tr;
          if (t_rowptr) {
            if (!t_col || !t_perm) {
              throw std::invalid_argument(
                  "[spmm] t_rowptr needs t_col and t_perm.");
            }
            tr = mlx_sparse::CSRTranspose{
                *t_rowptr, *t_col, *t_perm,
                make_long(t_long_rows, t_chunk_ptr, t_chunk_start, t_chunk_end,
                          t_long_row_threshold)};
          }
          return mlx_sparse::spmm_csr(
              rowptr, col, x, values, lng, tr, parse_reduce(reduce),
              stream.is_none() ? mx::StreamOrDevice{}
                               : nb::cast<mx::StreamOrDevice>(stream));
        },
        "rowptr"_a, "col"_a, "x"_a, "values"_a = nb::none(),
        nb::kw_only(),
        "long_rows"_a = nb::none(), "chunk_ptr"_a = nb::none(),
        "chunk_start"_a = nb::none(), "chunk_end"_a = nb::none(),
        "long_row_threshold"_a = 0,
        "t_rowptr"_a = nb::none(), "t_col"_a = nb::none(),
        "t_perm"_a = nb::none(), "t_long_rows"_a = nb::none(),
        "t_chunk_ptr"_a = nb::none(), "t_chunk_start"_a = nb::none(),
        "t_chunk_end"_a = nb::none(), "t_long_row_threshold"_a = 0,
        "reduce"_a = "sum", "stream"_a = nb::none(),
        R"(
            Low-level CSR SpMM. Prefer :func:`mlx_cluster.spmm_csr`.
        )");

    m.def(
        "sddmm",
        [](const mx::array& row,
           const mx::array& col,
           const mx::array& a,
           const mx::array& b,
           nb::object stream) {
          return mlx_sparse::sddmm(
              row, col, a, b,
              stream.is_none() ? mx::StreamOrDevice{}
                               : nb::cast<mx::StreamOrDevice>(stream));
        },
        "row"_a, "col"_a, "a"_a, "b"_a,
        nb::kw_only(), "stream"_a = nb::none(),
        R"(
            Per-edge dot product: ``out[e] = <a[row[e]], b[col[e]]>``.

            Returns:
                mlx.core.array: float32 array of shape ``[num_edges]``.
        )");

    m.def(
        "_edge_scores",
        [](const mx::array& row,
           const mx::array& col,
           const mx::array& a,
           const mx::array& b,
           float scale,
           nb::object stream) {
          return mlx_sparse::edge_scores(
              row, col, a, b, scale,
              stream.is_none() ? mx::StreamOrDevice{}
                               : nb::cast<mx::StreamOrDevice>(stream));
        },
        "row"_a, "col"_a, "a"_a, "b"_a,
        nb::kw_only(), "scale"_a = 1.0f, "stream"_a = nb::none(),
        R"(
            Low-level multi-head edge scores. Prefer
            :func:`mlx_cluster.edge_scores`.
        )");

    m.def(
        "_gatv2_scores",
        [](const mx::array& row,
           const mx::array& col,
           const mx::array& x_dst,
           const mx::array& x_src,
           const mx::array& att,
           const mx::array& rowptr,
           const mx::array& csr_col,
           const mx::array& csr_perm,
           const mx::array& t_rowptr,
           const mx::array& t_col,
           const mx::array& t_perm,
           std::optional<mx::array> long_rows,
           std::optional<mx::array> chunk_ptr,
           std::optional<mx::array> chunk_start,
           std::optional<mx::array> chunk_end,
           int long_row_threshold,
           std::optional<mx::array> t_long_rows,
           std::optional<mx::array> t_chunk_ptr,
           std::optional<mx::array> t_chunk_start,
           std::optional<mx::array> t_chunk_end,
           int t_long_row_threshold,
           float negative_slope,
           std::optional<mx::array> t_edge,
           std::optional<mx::array> owner,
           std::optional<mx::array> t_owner,
           nb::object stream) {
          auto make_long = [](auto& rows, auto& ptr, auto& start, auto& end,
                              int threshold)
              -> std::optional<mlx_sparse::LongRows> {
            if (!rows) {
              return std::nullopt;
            }
            if (!ptr || !start || !end) {
              throw std::invalid_argument(
                  "[gatv2_scores] long_rows needs chunk_ptr, chunk_start and chunk_end.");
            }
            return mlx_sparse::LongRows{*rows, *ptr, *start, *end, threshold};
          };
          mlx_sparse::CSRTranspose tr{
              t_rowptr, t_col, t_perm,
              make_long(t_long_rows, t_chunk_ptr, t_chunk_start, t_chunk_end,
                        t_long_row_threshold)};
          return mlx_sparse::gatv2_scores(
              row, col, x_dst, x_src, att, rowptr, csr_col, csr_perm, tr,
              make_long(long_rows, chunk_ptr, chunk_start, chunk_end,
                        long_row_threshold),
              negative_slope, t_edge, owner, t_owner,
              stream.is_none() ? mx::StreamOrDevice{}
                               : nb::cast<mx::StreamOrDevice>(stream));
        },
        "row"_a, "col"_a, "x_dst"_a, "x_src"_a, "att"_a,
        "rowptr"_a, "csr_col"_a, "csr_perm"_a,
        "t_rowptr"_a, "t_col"_a, "t_perm"_a,
        nb::kw_only(),
        "long_rows"_a = nb::none(), "chunk_ptr"_a = nb::none(),
        "chunk_start"_a = nb::none(), "chunk_end"_a = nb::none(),
        "long_row_threshold"_a = 0,
        "t_long_rows"_a = nb::none(), "t_chunk_ptr"_a = nb::none(),
        "t_chunk_start"_a = nb::none(), "t_chunk_end"_a = nb::none(),
        "t_long_row_threshold"_a = 0,
        "negative_slope"_a = 0.2f, "t_edge"_a = nb::none(),
        "owner"_a = nb::none(), "t_owner"_a = nb::none(),
        "stream"_a = nb::none(),
        R"(
            Low-level GATv2 attention scores. Prefer
            :func:`mlx_cluster.gatv2_scores`.
        )");

    // ---------------------------------------------------------------- community
    auto to_stream = [](nb::object stream) {
      return stream.is_none() ? mx::StreamOrDevice{}
                              : nb::cast<mx::StreamOrDevice>(stream);
    };

    m.def(
        "_segment_starts",
        [to_stream](const mx::array& idx, const mx::array& flag, int size,
                    int total, nb::object stream) {
          return mlx_community::segment_starts(idx, flag, size, total, to_stream(stream));
        },
        "idx"_a, "flag"_a, "size"_a, "total"_a, nb::kw_only(),
        "stream"_a = nb::none(),
        R"(
            ``start[idx[i]] = i`` for every flagged ``i`` (``idx`` sorted);
            other slots hold ``total``. Prefer
            :func:`mlx_cluster.community.segment_starts`.
        )");

    m.def(
        "_segment_sum",
        [to_stream](const mx::array& vals, const mx::array& start,
                    const mx::array& end, nb::object stream) {
          return mlx_community::segment_sum(vals, start, end, to_stream(stream));
        },
        "vals"_a, "start"_a, "end"_a, nb::kw_only(), "stream"_a = nb::none(),
        R"(
            ``sums[j] = vals[start[j]:end[j]].sum()`` without atomics. Prefer
            :func:`mlx_cluster.community.segment_sum`.
        )");

    m.def(
        "_louvain_move",
        [to_stream](const mx::array& rowptr, const mx::array& col,
                    const mx::array& w, const mx::array& comm,
                    const mx::array& k, const mx::array& sigma,
                    const mx::array& parity, const mx::array& age,
                    const mx::array& pending, const mx::array& salt, float g,
                    int hub_threshold, nb::object stream) {
          auto r = mlx_community::louvain_move(
              rowptr, col, w, comm, k, sigma, parity, age, pending, salt, g,
              hub_threshold, to_stream(stream));
          return nb::make_tuple(r[0], r[1]);
        },
        "rowptr"_a, "col"_a, "w"_a, "comm"_a, "k"_a, "sigma"_a, "parity"_a,
        "age"_a, "pending"_a, "salt"_a, "g"_a, "hub_threshold"_a,
        nb::kw_only(), "stream"_a = nb::none(),
        R"(
            Louvain local-moving proposals. Prefer
            :func:`mlx_cluster.community.louvain_move`.
        )");

    m.def(
        "_louvain_hub",
        [to_stream](const mx::array& rowptr, const mx::array& col,
                    const mx::array& w, const mx::array& comm,
                    const mx::array& k, const mx::array& sigma,
                    const mx::array& parity, const mx::array& hub_nodes,
                    const mx::array& hub_off, const mx::array& hub_size,
                    const mx::array& age, const mx::array& pending,
                    const mx::array& salt, float g, int scratch_total,
                    int tg_slots, nb::object stream) {
          auto r = mlx_community::louvain_hub(
              rowptr, col, w, comm, k, sigma, parity, hub_nodes, hub_off,
              hub_size, age, pending, salt, g, scratch_total, tg_slots,
              to_stream(stream));
          return nb::make_tuple(r[0], r[1]);
        },
        "rowptr"_a, "col"_a, "w"_a, "comm"_a, "k"_a, "sigma"_a, "parity"_a,
        "hub_nodes"_a, "hub_off"_a, "hub_size"_a, "age"_a, "pending"_a,
        "salt"_a, "g"_a, "scratch_total"_a, "tg_slots"_a = 2048,
        nb::kw_only(), "stream"_a = nb::none(),
        R"(
            Louvain proposals for hub rows. Prefer
            :func:`mlx_cluster.community.louvain_hub`.
        )");

    m.def(
        "_sigma_delta",
        [to_stream](const mx::array& old_comm, const mx::array& new_comm,
                    const mx::array& k, nb::object stream) {
          return mlx_community::sigma_delta(old_comm, new_comm, k, to_stream(stream));
        },
        "old_comm"_a, "new_comm"_a, "k"_a, nb::kw_only(),
        "stream"_a = nb::none(),
        R"(
            Change of community totals when nodes move. Prefer
            :func:`mlx_cluster.community.sigma_delta`.
        )");

    m.def(
        "_gatv2_attention",
        [](const mx::array& rowptr,
           const mx::array& csr_col,
           const mx::array& x_dst,
           const mx::array& x_src,
           const mx::array& att,
           float negative_slope,
           std::optional<mx::array> skip,
           std::optional<mx::array> t_rowptr,
           std::optional<mx::array> t_col,
           std::optional<mx::array> t_perm,
           nb::object stream) {
          auto outs = mlx_sparse::gatv2_attention(
              rowptr, csr_col, x_dst, x_src, att, negative_slope, skip,
              t_rowptr, t_col, t_perm,
              stream.is_none() ? mx::StreamOrDevice{}
                               : nb::cast<mx::StreamOrDevice>(stream));
          return nb::make_tuple(outs[0], outs[1], outs[2]);
        },
        "rowptr"_a, "csr_col"_a, "x_dst"_a, "x_src"_a, "att"_a,
        nb::kw_only(), "negative_slope"_a = 0.2f, "skip"_a = nb::none(),
        "t_rowptr"_a = nb::none(), "t_col"_a = nb::none(),
        "t_perm"_a = nb::none(), "stream"_a = nb::none(),
        R"(
            Low-level fused GATv2 attention. Prefer
            :func:`mlx_cluster.gatv2_attention`.
        )");
}
