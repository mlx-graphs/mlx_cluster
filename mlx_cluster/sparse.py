"""Sparse x dense matrix multiplication (SpMM) for message passing.

These ops compute ``out = A @ x`` where ``A`` is a sparse adjacency matrix
and ``x`` is a dense node-feature matrix, without materialising the
``[num_edges, features]`` array that gather-scatter message passing creates.

Conventions (match ``mlx_graphs`` ``edge_index = [src, dst]``):

* ``row`` = destination node of each edge (``edge_index[1]``)
* ``col`` = source node of each edge      (``edge_index[0]``)

so ``spmm_coo(edge_index[1], edge_index[0], x)`` sums each node's incoming
neighbour features, i.e. the same as
``scatter(x[edge_index[0]], edge_index[1], num_nodes, "add")``.

Reductions: ``"sum"``, ``"mean"``, ``"max"`` and ``"min"`` (per feature).
Both ops are differentiable w.r.t. ``x`` and ``values``.
"""

from typing import Literal, NamedTuple, Optional

import mlx.core as mx
import numpy as np

from ._ext import (
    _edge_scores,
    _gatv2_attention,
    _gatv2_scores,
    _spmm_coo,
    _spmm_csr,
    sddmm,
)

SpMMReduce = Literal["sum", "add", "mean", "max", "min"]

__all__ = [
    "CSR",
    "CSRTranspose",
    "LongRows",
    "coo_to_csr",
    "edge_scores",
    "gatv2_attention",
    "gatv2_scores",
    "sddmm",
    "spmm_coo",
    "spmm_csr",
]


class LongRows(NamedTuple):
    """Load-balancing metadata for CSR rows with many edges.

    Rows with more than ``threshold`` edges are not handled by the regular
    one-thread-per-(row, feature) CSR kernel, where a single thread would
    loop over every edge of a hub node. Instead each such row is cut into
    chunks of at most ``chunk_size`` consecutive edges, each chunk is summed
    by its own GPU threadgroup, and the chunk sums are added in a fixed
    order (results stay deterministic). Built by :func:`coo_to_csr`.

    Attributes:
        rows: ``int64 [L]`` ids of the long rows.
        chunk_ptr: ``int64 [L + 1]``; long row ``l`` owns chunks
            ``chunk_ptr[l]:chunk_ptr[l + 1]``.
        chunk_start: ``int64 [K]`` first edge of each chunk.
        chunk_end: ``int64 [K]`` one past the last edge of each chunk.
        threshold: rows with more edges than this are "long".
        owner: optional ``int64 [K]``: the long row of each chunk, as an
            index into ``rows`` (used by :func:`gatv2_scores`; computed from
            ``chunk_ptr`` when ``None``).
    """

    rows: mx.array
    chunk_ptr: mx.array
    chunk_start: mx.array
    chunk_end: mx.array
    threshold: int
    owner: Optional[mx.array] = None


def build_long_rows(
    rowptr: mx.array, threshold: int = 256, chunk_size: int = 2048
) -> Optional[LongRows]:
    """Finds rows with more than ``threshold`` edges and splits them into
    chunks of at most ``chunk_size`` edges. Returns ``None`` if there are none.

    Runs once per graph (it reads ``rowptr`` back to the host).
    """
    if threshold < 0 or chunk_size < 1:
        raise ValueError("threshold must be >= 0 and chunk_size >= 1")
    rp = np.array(rowptr, dtype=np.int64)
    deg = np.diff(rp)
    rows = np.nonzero(deg > threshold)[0]
    if rows.size == 0:
        return None
    n_chunks = (deg[rows] + chunk_size - 1) // chunk_size
    chunk_ptr = np.concatenate([[0], np.cumsum(n_chunks)]).astype(np.int64)
    owner = np.repeat(rows, n_chunks)  # long row of each chunk
    local = np.arange(chunk_ptr[-1]) - np.repeat(chunk_ptr[:-1], n_chunks)
    start = rp[owner] + local * chunk_size
    end = np.minimum(start + chunk_size, rp[owner + 1])
    return LongRows(
        rows=mx.array(rows.astype(np.int64)),
        chunk_ptr=mx.array(chunk_ptr),
        chunk_start=mx.array(start.astype(np.int64)),
        chunk_end=mx.array(end.astype(np.int64)),
        threshold=int(threshold),
        owner=mx.array(np.repeat(np.arange(rows.size, dtype=np.int64), n_chunks)),
    )


class CSRTranspose(NamedTuple):
    """The transpose of a :class:`CSR` matrix (edges grouped by source node).

    Used by :func:`spmm_csr` for the backward pass ``A^T @ grad``, so the
    gradient w.r.t. ``x`` also runs on the deterministic, atomic-free CSR
    kernel. Built by :func:`coo_to_csr` (``transpose=True``).

    Attributes:
        rowptr: ``int64 [num_cols + 1]``.
        col: ``int64 [num_edges]`` destination (original row) of each edge.
        perm: ``int64 [num_edges]``; transposed edge ``i`` is CSR edge
            ``perm[i]`` (used to reorder edge values).
        long_rows: optional :class:`LongRows` for high out-degree nodes.
        edge: optional ``[num_edges]``: the original (COO input) index of each
            transposed edge, ``CSR.perm[perm]`` (used by :func:`gatv2_scores`;
            computed on every call when ``None``).
    """

    rowptr: mx.array
    col: mx.array
    perm: mx.array
    long_rows: Optional[LongRows] = None
    edge: Optional[mx.array] = None


class CSR(NamedTuple):
    """A sparse matrix in CSR format.

    Attributes:
        rowptr: ``int64 [num_rows + 1]``; row ``r`` owns edges
            ``rowptr[r]:rowptr[r + 1]``.
        col: ``int64 [num_edges]`` column (source node) of each edge.
        values: optional ``[num_edges]`` edge weights, in CSR order.
        perm: ``[num_edges]`` permutation such that ``col == input_col[perm]``.
            Use it to reorder any other per-edge array into CSR order.
        long_rows: optional :class:`LongRows` metadata for high-degree rows.
        transpose: optional :class:`CSRTranspose`, used for the backward pass.
    """

    rowptr: mx.array
    col: mx.array
    values: Optional[mx.array]
    perm: mx.array
    long_rows: Optional[LongRows] = None
    transpose: Optional[CSRTranspose] = None

    @property
    def num_rows(self) -> int:
        return self.rowptr.size - 1


def _check_reduce(reduce: str) -> str:
    if reduce in ("sum", "add"):
        return "sum"
    if reduce in ("mean", "max", "min"):
        return reduce
    raise ValueError(
        f"reduce must be 'sum', 'add', 'mean', 'max' or 'min', got {reduce!r}"
    )


def _kernel_reduce(reduce: str) -> str:
    # "mean" is a sum divided by the degree afterwards
    return "sum" if reduce == "mean" else reduce


def coo_to_csr(
    row: mx.array,
    col: mx.array,
    num_rows: int,
    values: Optional[mx.array] = None,
    long_row_threshold: Optional[int] = 256,
    chunk_size: int = 2048,
    transpose: bool = True,
    num_cols: Optional[int] = None,
) -> CSR:
    """Converts a COO edge list into CSR (sorted by ``row``).

    This needs a sort, so compute it once per graph and reuse it.

    Args:
        long_row_threshold: rows with more edges than this get the
            load-balanced long-row path in :func:`spmm_csr` (see
            :class:`LongRows`). ``None`` disables it and keeps the conversion
            fully lazy (no host read-back), e.g. inside ``mx.compile``.
        chunk_size: maximum number of edges per long-row chunk.
        transpose: also build the transposed CSR (one more sort, ~3 extra
            index arrays) so the backward pass of :func:`spmm_csr` uses the
            CSR kernel: deterministic and atomic-free. Set ``False`` to save
            the memory when you only need the forward pass.
        num_cols: number of columns (source nodes), i.e. ``x.shape[0]`` in
            :func:`spmm_csr`. Defaults to ``num_rows`` (square adjacency).
    """
    row = row.astype(mx.int64)
    perm = mx.argsort(row)
    # int32 counts: MLX's GPU scatter does not support int64 inputs/updates.
    counts = mx.zeros((num_rows,), dtype=mx.int32).at[row].add(1)
    rowptr = mx.concatenate(
        [mx.zeros((1,), dtype=mx.int64), mx.cumsum(counts.astype(mx.int64))]
    )
    long_rows = (
        None
        if long_row_threshold is None
        else build_long_rows(rowptr, long_row_threshold, chunk_size)
    )
    col_csr = col.astype(mx.int64)[perm]

    csr_t = None
    if transpose:
        n_cols = num_rows if num_cols is None else num_cols
        perm_t = mx.argsort(col_csr)  # CSR edge index of each transposed edge
        counts_t = mx.zeros((n_cols,), dtype=mx.int32).at[col_csr].add(1)
        rowptr_t = mx.concatenate(
            [mx.zeros((1,), dtype=mx.int64), mx.cumsum(counts_t.astype(mx.int64))]
        )
        csr_t = CSRTranspose(
            rowptr=rowptr_t,
            col=row[perm][perm_t],
            perm=perm_t.astype(mx.int64),
            long_rows=(
                None
                if long_row_threshold is None
                else build_long_rows(rowptr_t, long_row_threshold, chunk_size)
            ),
            edge=perm[perm_t],
        )

    return CSR(
        rowptr=rowptr,
        col=col_csr,
        values=None if values is None else values[perm],
        perm=perm,
        long_rows=long_rows,
        transpose=csr_t,
    )


def spmm_coo(
    row: mx.array,
    col: mx.array,
    x: mx.array,
    values: Optional[mx.array] = None,
    num_rows: Optional[int] = None,
    reduce: SpMMReduce = "sum",
    *,
    stream=None,
) -> mx.array:
    """SpMM with ``A`` given as a COO edge list (any edge order).

    ``out[r] = reduce_{e : row[e] == r} values[e] * x[col[e]]``

    GPU kernel: one thread per (edge, feature) with atomic adds (``max``/``min``
    use integer atomics on an order-preserving encoding of the floats).

    Args:
        row: ``[num_edges]`` destination node of each edge.
        col: ``[num_edges]`` source node of each edge.
        x: ``[num_nodes, features]`` node features.
        values: optional ``[num_edges]`` edge weights.
        num_rows: number of output rows. Defaults to ``x.shape[0]``.
        reduce: how the messages ``values[e] * x[col[e]]`` arriving at a row
            are combined, per feature: ``"sum"`` (or ``"add"``), ``"mean"``,
            ``"max"`` or ``"min"``. Rows without edges give ``0`` for every
            reduction. For ``"max"``/``"min"``, the gradient goes to every edge
            whose message equals the output (ties included), as in MLX's
            ``scatter`` max/min; ``mx.jvp`` is not supported for them.

    Returns:
        ``[num_rows, features]`` array with the dtype of ``x``.
    """
    reduce = _check_reduce(reduce)
    n = x.shape[0] if num_rows is None else num_rows
    out = _spmm_coo(row, col, x, n, values, reduce=_kernel_reduce(reduce), stream=stream)
    if reduce == "mean":
        deg = mx.zeros((n,), dtype=mx.int32).at[row].add(1).astype(mx.float32)
        out = out / mx.maximum(deg, 1.0)[:, None]
    return out.astype(x.dtype)


def spmm_csr(
    rowptr: mx.array,
    col: mx.array,
    x: mx.array,
    values: Optional[mx.array] = None,
    reduce: SpMMReduce = "sum",
    *,
    long_rows: Optional[LongRows] = None,
    transpose: Optional[CSRTranspose] = None,
    stream=None,
) -> mx.array:
    """SpMM with ``A`` given in CSR format (see :func:`coo_to_csr`).

    GPU kernel: one thread per (row, feature), no atomics, deterministic.

    Args:
        rowptr: ``[num_rows + 1]`` row pointer.
        col: ``[num_edges]`` source node of each edge, in CSR order.
        x: ``[num_nodes, features]`` node features.
        values: optional ``[num_edges]`` edge weights, in CSR order.
        reduce: how the messages ``values[e] * x[col[e]]`` arriving at a row
            are combined, per feature: ``"sum"`` (or ``"add"``), ``"mean"``,
            ``"max"`` or ``"min"``. Rows without edges give ``0`` for every
            reduction. For ``"max"``/``"min"``, the gradient goes to every edge
            whose message equals the output (ties included), as in MLX's
            ``scatter`` max/min; ``mx.jvp`` is not supported for them.
        long_rows: optional :class:`LongRows` (``CSR.long_rows`` from
            :func:`coo_to_csr`). Strongly recommended for graphs with hub
            nodes: without it a single thread loops over each hub's edges.
        transpose: optional :class:`CSRTranspose` (``CSR.transpose``). With
            it, the gradient w.r.t. ``x`` uses the CSR kernel on the
            transpose (deterministic); without it, the COO kernel.

    Returns:
        ``[rowptr.size - 1, features]`` array with the dtype of ``x``.
    """
    reduce = _check_reduce(reduce)
    kwargs = {}
    if long_rows is not None:
        kwargs.update(
            long_rows=long_rows.rows,
            chunk_ptr=long_rows.chunk_ptr,
            chunk_start=long_rows.chunk_start,
            chunk_end=long_rows.chunk_end,
            long_row_threshold=long_rows.threshold,
        )
    if transpose is not None:
        kwargs.update(t_rowptr=transpose.rowptr, t_col=transpose.col, t_perm=transpose.perm)
        lt = transpose.long_rows
        if lt is not None:
            kwargs.update(
                t_long_rows=lt.rows,
                t_chunk_ptr=lt.chunk_ptr,
                t_chunk_start=lt.chunk_start,
                t_chunk_end=lt.chunk_end,
                t_long_row_threshold=lt.threshold,
            )
    out = _spmm_csr(
        rowptr, col, x, values, reduce=_kernel_reduce(reduce), stream=stream, **kwargs
    )
    if reduce == "mean":
        deg = (rowptr[1:] - rowptr[:-1]).astype(mx.float32)
        out = out / mx.maximum(deg, 1.0)[:, None]
    return out.astype(x.dtype)


def edge_scores(
    row: mx.array,
    col: mx.array,
    a: mx.array,
    b: mx.array,
    scale: float = 1.0,
    *,
    stream=None,
) -> mx.array:
    """Multi-head dot product per edge, the attention scores of graph
    transformers (e.g. ``TransformerConv``).

    ``out[e, h] = scale * <a[row[e], h], b[col[e], h]>``

    Equivalent to ``scale * (a[row] * b[col]).sum(-1)`` without materialising
    the two ``[num_edges, heads, channels]`` gathers. Differentiable w.r.t.
    ``a`` and ``b``: both gradients are computed with the SpMM kernels.

    GPU kernel: one SIMD group per (edge, head), all heads in one launch.

    Args:
        row: ``[num_edges]`` index into ``a`` (e.g. the destination node,
            whose queries are in ``a``).
        col: ``[num_edges]`` index into ``b`` (e.g. the source node, whose
            keys are in ``b``).
        a: ``[num_a, heads, channels]``, or ``[num_a, channels]`` for one head.
        b: ``[num_b, heads, channels]``, or ``[num_b, channels]`` for one head.
            ``num_a`` and ``num_b`` may differ (bipartite graphs).
        scale: factor applied to every score, e.g. ``1 / sqrt(channels)``.

    Returns:
        ``[num_edges, heads]`` (``[num_edges]`` for 2-D inputs), with the
        dtype of ``a``.
    """
    if a.ndim != b.ndim or a.ndim not in (2, 3):
        raise ValueError(
            "a and b must both be [num_nodes, heads, channels] or both "
            f"[num_nodes, channels], got shapes {a.shape} and {b.shape}."
        )
    single_head = a.ndim == 2
    if single_head:
        a, b = a[:, None, :], b[:, None, :]
    out = _edge_scores(row, col, a, b, scale=float(scale), stream=stream)
    if single_head:
        out = out[:, 0]
    return out.astype(a.dtype)


def gatv2_scores(
    row: mx.array,
    col: mx.array,
    x_dst: mx.array,
    x_src: mx.array,
    att: mx.array,
    negative_slope: float = 0.2,
    *,
    csr: Optional[CSR] = None,
    stream=None,
) -> mx.array:
    """GATv2 attention scores (logits, before the softmax), one per edge and
    head.

    ``out[e, h] = sum_c att[h, c] * leaky_relu(x_src[col[e], h, c] + x_dst[row[e], h, c])``

    Equivalent to ``(leaky_relu(x_src[col] + x_dst[row]) * att).sum(-1)``
    without materialising the ``[num_edges, heads, channels]`` gathers, in the
    forward or the backward pass. Differentiable w.r.t. ``x_dst``, ``x_src``
    and ``att`` (not ``mx.jvp``, ``mx.vmap`` or second order).

    GPU kernels: forward, one SIMD group per (edge, head). Backward, no
    atomics: one thread per (node, feature) sums the node's edges on the CSR
    (``grad_x_dst``) or on its transpose (``grad_x_src``), deterministic.
    Hub nodes use the chunked long-row path of :func:`spmm_csr` when the CSR
    has :class:`LongRows`.

    Args:
        row: ``[num_edges]`` destination node of each edge (``edge_index[1]``).
        col: ``[num_edges]`` source node of each edge (``edge_index[0]``).
        x_dst: ``[num_dst, heads, channels]`` (or ``[num_dst, channels]``)
            features of the destination nodes.
        x_src: ``[num_src, heads, channels]`` (or ``[num_src, channels]``)
            features of the source nodes.
        att: ``[heads, channels]`` (or ``[1, heads, channels]``, or
            ``[channels]`` for 2-D features) attention vector.
        negative_slope: slope of the LeakyReLU for negative inputs.
        csr: the CSR of these edges from :func:`coo_to_csr`
            (``coo_to_csr(row, col, num_dst, num_cols=num_src)``), with its
            transpose. Only the backward pass uses it. Build it once per graph
            and pass it; when omitted, it is built on every call (a sort and,
            for the long rows, a read-back to the host). Edge lists in int32
            or int64 are used as they are on the GPU (no per-call conversion).

    Returns:
        ``[num_edges, heads]`` (``[num_edges]`` for 2-D features), with the
        dtype of ``x_dst``.
    """
    if x_dst.ndim != x_src.ndim or x_dst.ndim not in (2, 3):
        raise ValueError(
            "x_dst and x_src must both be [num_nodes, heads, channels] or both "
            f"[num_nodes, channels], got shapes {x_dst.shape} and {x_src.shape}."
        )
    single_head = x_dst.ndim == 2
    if single_head:
        x_dst, x_src = x_dst[:, None, :], x_src[:, None, :]
    att = att.reshape(x_dst.shape[1:])
    if csr is None:
        csr = coo_to_csr(row, col, x_dst.shape[0], num_cols=x_src.shape[0])
    if csr.transpose is None:
        raise ValueError(
            "gatv2_scores needs the transposed CSR (coo_to_csr(..., transpose=True))."
        )
    t = csr.transpose
    kwargs = {}
    for prefix, lr in (("", csr.long_rows), ("t_", t.long_rows)):
        if lr is not None:
            kwargs.update(
                {
                    f"{prefix}long_rows": lr.rows,
                    f"{prefix}chunk_ptr": lr.chunk_ptr,
                    f"{prefix}chunk_start": lr.chunk_start,
                    f"{prefix}chunk_end": lr.chunk_end,
                    f"{prefix}long_row_threshold": lr.threshold,
                    f"{prefix}owner": lr.owner,
                }
            )
    # Graph-only arrays precomputed by coo_to_csr, so they are not rebuilt on
    # every call (older CSRs without them still work).
    kwargs["t_edge"] = t.edge
    out = _gatv2_scores(
        row,
        col,
        x_dst,
        x_src,
        att,
        csr.rowptr,
        csr.col,
        csr.perm,
        t.rowptr,
        t.col,
        t.perm,
        negative_slope=float(negative_slope),
        stream=stream,
        **kwargs,
    )
    if single_head:
        out = out[:, 0]
    return out.astype(x_dst.dtype)


# Channels per head handled by the fused GPU kernel (lanes hold up to 4 each).
_GATV2_ATTENTION_MAX_CHANNELS = 128


def _gatv2_attention_reference(rowptr, col, x_dst, x_src, att, slope, skip):
    """gatv2_attention with MLX operations (for more than 128 channels per
    head, and as the reference of the tests): scores, segment softmax and
    weighted sum, with the [num_edges, heads, channels] gathers."""
    n, heads = x_dst.shape[0], x_dst.shape[1]
    row = mx.array(np.repeat(np.arange(n), np.diff(np.array(rowptr))))
    if col.size == 0:
        return (
            mx.zeros(x_dst.shape, mx.float32),
            mx.full((n, heads), -float("inf")),
            mx.zeros((n, heads)),
        )
    col = col.astype(mx.int64)
    src = x_src.astype(mx.float32)[col]
    z = src + x_dst.astype(mx.float32)[row]
    s = (mx.where(z > 0, z, slope * z) * att.astype(mx.float32)).sum(-1)
    if skip is not None:
        s = mx.where(skip[:, None], -float("inf"), s)
    # the max only keeps exp() in range: no gradient through it
    m = mx.stop_gradient(mx.full((n, heads), -float("inf")).at[row].maximum(s))
    p = mx.exp(s - m[row])
    if skip is not None:
        p = mx.where(skip[:, None], 0.0, p)
    total = mx.zeros((n, heads)).at[row].add(p)
    w = p / mx.where(total > 0, total, 1.0)[row]
    out = mx.zeros(x_dst.shape, mx.float32).at[row].add(w[..., None] * src)
    return out, m, total


def gatv2_attention(
    x_dst: mx.array,
    x_src: mx.array,
    att: mx.array,
    negative_slope: float = 0.2,
    *,
    csr: CSR,
    skip: Optional[mx.array] = None,
    return_stats: bool = False,
    stream=None,
):
    """Fused GATv2 attention: the scores, their softmax over each
    destination's incoming edges and the weighted sum of the source
    features, in one pass.

    Equals :func:`gatv2_scores`, then a segment softmax, then :func:`spmm_csr`
    per head, without writing the ``[num_edges, heads]`` scores or weights and
    reading each source row once::

        s[e, h]   = sum_c att[h, c] * leaky_relu(x_src[col[e], h, c] + x_dst[row[e], h, c])
        out[i, h] = sum_{e: row[e] == i} softmax_i(s)[e, h] * x_src[col[e], h, :]

    GPU kernels: forward, one SIMD group per (destination, head), lanes over
    the channels (so a source row is read contiguously), an online softmax
    over the destination's edges in CSR order, two edges per step. Backward,
    one pass over the CSR (destination features, ``att``) and one over its
    transpose (source features), recomputing the weights from the saved
    softmax statistics. No atomics, deterministic. Hub nodes are walked by a
    single SIMD group (no long-row split yet).

    Differentiable w.r.t. ``x_dst``, ``x_src`` and ``att`` when ``csr`` has
    its transpose (the default of :func:`coo_to_csr`); the returned
    statistics are treated as constants. Not ``mx.jvp``, ``mx.vmap`` or
    second order.

    Args:
        x_dst: ``[num_dst, heads, channels]`` (or ``[num_dst, channels]``).
        x_src: ``[num_src, heads, channels]`` (or ``[num_src, channels]``).
        att: ``[heads, channels]`` (or ``[1, heads, channels]``, or
            ``[channels]`` for 2-D features).
        negative_slope: slope of the LeakyReLU for negative inputs.
        csr: the CSR of the edges grouped by destination,
            ``coo_to_csr(row, col, num_dst, num_cols=num_src)`` with
            ``row = edge_index[1]``, ``col = edge_index[0]``. Its transpose
            is needed for gradients.
        skip: optional ``[num_edges]`` boolean, in the original edge order:
            ``True`` leaves the edge out of the softmax (as a score of
            ``-inf``), e.g. the input self-loops of ``GATv2Conv``.
        return_stats: also return the softmax statistics ``row_max`` and
            ``row_sum``, ``[num_dst, heads]`` (``-inf`` / ``0`` for a
            destination without edges).

    Returns:
        ``[num_dst, heads, channels]`` (``[num_dst, channels]`` for 2-D
        features), zero for a destination without edges; with
        ``return_stats``, ``(out, row_max, row_sum)``.
    """
    if x_dst.ndim != x_src.ndim or x_dst.ndim not in (2, 3):
        raise ValueError(
            "x_dst and x_src must both be [num_nodes, heads, channels] or both "
            f"[num_nodes, channels], got shapes {x_dst.shape} and {x_src.shape}."
        )
    single_head = x_dst.ndim == 2
    if single_head:
        x_dst, x_src = x_dst[:, None, :], x_src[:, None, :]
    att = att.reshape(x_dst.shape[1:])
    if skip is not None:
        if skip.shape != csr.col.shape:
            raise ValueError("skip must have one entry per edge.")
        skip = skip.astype(mx.bool_)[csr.perm]  # CSR order, as the kernel reads it

    if x_dst.shape[2] > _GATV2_ATTENTION_MAX_CHANNELS:
        out, row_max, row_sum = _gatv2_attention_reference(
            csr.rowptr, csr.col, x_dst, x_src, att, float(negative_slope), skip
        )
    else:
        t = csr.transpose
        out, row_max, row_sum = _gatv2_attention(
            csr.rowptr,
            csr.col,
            x_dst,
            x_src,
            att,
            negative_slope=float(negative_slope),
            skip=skip,
            t_rowptr=None if t is None else t.rowptr,
            t_col=None if t is None else t.col,
            t_perm=None if t is None else t.perm,
            stream=stream,
        )
    if single_head:
        out, row_max, row_sum = out[:, 0], row_max[:, 0], row_sum[:, 0]
    out = out.astype(x_dst.dtype)
    return (out, row_max, row_sum) if return_stats else out
