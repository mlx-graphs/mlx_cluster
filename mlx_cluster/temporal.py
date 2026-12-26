"""Disjoint and temporal neighbor sampling (pyg-lib's ``disjoint=True`` and
``temporal_strategy``), on the CPU in C++."""

from typing import List, NamedTuple, Optional, Sequence

import mlx.core as mx
import numpy as np

from ._ext import _temporal_neighbor_sample


class TemporalSamplerOutput(NamedTuple):
    """Output of :func:`temporal_neighbor_sample` (int64 NumPy arrays).

    Attributes:
        node: Global id of every sampled node. The seeds come first, in
            order; a node sampled for several seeds appears once per seed.
        batch: Position of the seed every node was sampled for.
        row: Local id of the source (sampled neighbor) of every edge.
        col: Local id of the target of every edge.
        edge: CSC position of every sampled edge.
        num_sampled_nodes: ``[#seeds, #new nodes at hop 1, ...]``.
        num_sampled_edges: Number of sampled edges per hop.
    """

    node: np.ndarray
    batch: np.ndarray
    row: np.ndarray
    col: np.ndarray
    edge: np.ndarray
    num_sampled_nodes: List[int]
    num_sampled_edges: List[int]


def _index(array) -> np.ndarray:
    """A contiguous 1-D int64 NumPy array (from NumPy, MLX or a list)."""
    return np.ascontiguousarray(np.asarray(array), dtype=np.int64).reshape(-1)


def temporal_neighbor_sample(
    colptr,
    row,
    seeds,
    num_neighbors: Sequence[int],
    seed_time=None,
    csc_time=None,
    replace: bool = False,
    temporal_strategy: str = "uniform",
    seed: Optional[int] = None,
) -> TemporalSamplerOutput:
    """Samples one K-hop subgraph per seed, optionally respecting time.

    Every seed gets its own subgraph (``disjoint``): nodes are deduplicated
    per seed, and every output node records the position of its seed. With
    ``seed_time`` and ``csc_time``, a neighbor is only sampled for a seed if
    its time is not later than the seed's (``<=``).

    The frontier of every hop is visited in order of local id, and a node
    gets a new local id the first time its seed reaches it. With all
    neighbors (``-1``, or at most ``k`` valid ones without replacement) or
    ``temporal_strategy="last"``, the output is exactly pyg-lib's; uniform
    random samples follow the same distribution.

    The sampler runs without holding the GIL, so another Python thread (a
    training loop) can run at the same time.

    Args:
        colptr: CSC column pointers, ``[num_nodes + 1]``.
        row: Source node of every CSC entry. With time, the entries of every
            column must be sorted by ``csc_time``.
        seeds: Seed nodes. Duplicates are separate seeds.
        num_neighbors: Number of neighbors to sample per node at every hop
            (``-1`` keeps all valid neighbors).
        seed_time: Time of every seed. Time is used only when both
            ``seed_time`` and ``csc_time`` are given.
        csc_time: Time of every CSC entry (time of the edge, or of its
            source node).
        replace: Sample with replacement.
        temporal_strategy: ``"uniform"`` samples uniformly among the valid
            neighbors; ``"last"`` keeps the ``k`` most recent ones.
        seed: Seed of the sampler's random numbers. If ``None``, it is drawn
            from MLX's global RNG, so ``mx.random.seed(...)`` makes sampling
            reproducible.

    Returns:
        A :class:`TemporalSamplerOutput`.

    Example:
        >>> import numpy as np
        >>> colptr = np.array([0, 2, 3, 3])  # 0 <- {1, 2}, 1 <- {0}
        >>> row = np.array([1, 2, 0])
        >>> out = temporal_neighbor_sample(colptr, row, np.array([0]), [-1])
        >>> out.node.tolist(), out.row.tolist(), out.col.tolist()
        ([0, 1, 2], [1, 2], [0, 0])
    """
    if temporal_strategy not in ("uniform", "last"):
        raise ValueError(
            "temporal_strategy must be 'uniform' or 'last' "
            f"(got '{temporal_strategy}')"
        )
    colptr = _index(colptr)
    row = _index(row)
    seeds = _index(seeds)
    if colptr.size == 0:
        raise ValueError("colptr must have at least one entry")

    if seed_time is not None and csc_time is not None:
        seed_time = np.asarray(seed_time).reshape(-1)
        csc_time = np.asarray(csc_time).reshape(-1)
        # Compare as NumPy would: in float64 if either is floating point.
        floating = np.issubdtype(seed_time.dtype, np.floating) or np.issubdtype(
            csc_time.dtype, np.floating
        )
        dtype = np.float64 if floating else np.int64
        seed_time = np.ascontiguousarray(seed_time, dtype=dtype)
        csc_time = np.ascontiguousarray(csc_time, dtype=dtype)
    else:
        seed_time = csc_time = None

    if seed is None:
        seed = int(mx.random.randint(0, 2**31 - 1, shape=()).item())

    out = _temporal_neighbor_sample(
        colptr,
        row,
        seeds,
        [int(k) for k in num_neighbors],
        seed_time,
        csc_time,
        bool(replace),
        temporal_strategy,
        int(seed),
    )
    return TemporalSamplerOutput(*out)
