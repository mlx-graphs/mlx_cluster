"""Kernels of parallel Louvain community detection.

Building blocks for ``mlx_graphs.algorithms.community.louvain``; they are
not a community-detection API on their own. A graph level is a CSR
``(rowptr, col, w)`` of arcs sorted by ``(src, dst)``; ``comm[u]`` is the
community of node ``u``, ``k[u]`` its weighted degree and ``sigma[c]`` the
total degree of community ``c``. Indices are ``int32``, weights ``float32``.

Every op runs on CPU and, in builds with Metal, on the GPU (the default
device decides). None is differentiable.

* :func:`segment_starts` / :func:`segment_sum`: sums over the groups of a
  sorted array without atomics (many float atomic adds into one slot
  serialise on Apple GPUs).
* :func:`louvain_move`: proposal of every node for one parallel sweep, one
  SIMD group per node; rows longer than ``hub_threshold`` get ``-2``.
* :func:`louvain_hub`: the same proposals for those hub rows, one
  threadgroup per row with a hash table in threadgroup memory.
* :func:`sigma_delta`: change of the community totals after a sweep, atomics
  only for the nodes that move.
"""

from typing import Optional, Tuple

import mlx.core as mx

from ._ext import _louvain_hub, _louvain_move, _segment_starts, _segment_sum, _sigma_delta

__all__ = [
    "louvain_hub",
    "louvain_move",
    "segment_starts",
    "segment_sum",
    "sigma_delta",
]


def _active(n: int, age: Optional[mx.array], pending: Optional[mx.array]):
    if age is None:
        age = mx.zeros((n,), dtype=mx.int32)
    if pending is None:
        pending = mx.zeros((n,), dtype=mx.int32)
    return age, pending


def _salt(salt) -> mx.array:
    if salt is None:
        return mx.array([0], dtype=mx.uint32)
    if not isinstance(salt, mx.array):
        salt = mx.array(salt)
    return salt.astype(mx.uint32).reshape(1)


def _parity(parity) -> mx.array:
    if not isinstance(parity, mx.array):
        parity = mx.array(parity)
    return parity.astype(mx.int32).reshape(1)


def segment_starts(idx: mx.array, flag: mx.array, size: int, total: int) -> mx.array:
    """First position of every group of a sorted key array.

    ``start[idx[i]] = i`` for every ``i < total`` with ``flag[i]``; slots no
    flagged entry writes hold ``total``. ``idx`` must be non-decreasing, so
    no two flagged entries write the same slot.

    Args:
        idx: ``int32 [>= total]`` group id of each entry, sorted.
        flag: ``bool [>= total]`` entries that start a group.
        size: number of groups (length of the output).
        total: number of entries used.

    Returns:
        ``int32 [size]``.
    """
    return _segment_starts(idx, flag, size, total)


def segment_sum(vals: mx.array, start: mx.array, end: mx.array) -> mx.array:
    """``sums[j] = vals[start[j]:end[j]].sum()``, one thread per range.

    Args:
        vals: ``float32 [T]``.
        start, end: ``int32 [S]`` range bounds into ``vals``.

    Returns:
        ``float32 [S]``.
    """
    return _segment_sum(vals, start, end)


def louvain_move(
    rowptr: mx.array,
    col: mx.array,
    w: mx.array,
    comm: mx.array,
    k: mx.array,
    sigma: mx.array,
    parity,
    g: float,
    hub_threshold: int,
    age: Optional[mx.array] = None,
    pending: Optional[mx.array] = None,
    salt=None,
) -> Tuple[mx.array, mx.array]:
    """Local-moving proposals of one parallel Louvain sweep.

    Node ``u`` scores every neighbouring community ``c != comm[u]`` with
    ``w(u, c) - g * k[u] * sigma[c]`` (ties: smallest
    ``uint32(c * 2654435761 + salt)``) and compares the best with staying,
    ``w(u, comm[u]) - g * k[u] * (sigma[comm[u]] - k[u])``. It moves only if
    the best is better and on the side the up-down rule allows (``parity``
    0: smaller id than ``comm[u]``, 1: larger); otherwise it waits.

    A node is skipped (keeps its community) if ``pending[u] == 0``,
    ``age[u] >= 2`` and ``age[v] >= 2`` for all neighbours ``v``.
    ``age`` / ``pending`` default to "every node active".

    Args:
        rowptr: ``int32 [n + 1]``.
        col, w: ``int32 [A]``, ``float32 [A]`` arcs, sorted by row.
        comm, k: ``int32 [n]``, ``float32 [n]``.
        sigma: ``float32 [n]`` total degree of each community id.
        parity: 0 or 1 (int or scalar array).
        g: resolution divided by ``2m``.
        hub_threshold: rows with more arcs get target ``-2``.
        age, pending: ``int32 [n]``.
        salt: tie-break salt (``uint32`` scalar), changed every sweep.

    Returns:
        ``(target int32 [n], slack float32 [n])``: proposed community and
        its margin over staying (0 when the node stays).
    """
    age, pending = _active(comm.shape[0], age, pending)
    return _louvain_move(
        rowptr, col, w, comm, k, sigma, _parity(parity), age, pending, _salt(salt),
        float(g), int(hub_threshold),
    )


def louvain_hub(
    rowptr: mx.array,
    col: mx.array,
    w: mx.array,
    comm: mx.array,
    k: mx.array,
    sigma: mx.array,
    parity,
    g: float,
    hub_nodes: mx.array,
    hub_off: mx.array,
    hub_size: mx.array,
    scratch_total: int,
    tg_slots: int = 2048,
    age: Optional[mx.array] = None,
    pending: Optional[mx.array] = None,
    salt=None,
) -> Tuple[mx.array, mx.array]:
    """:func:`louvain_move` for the hub rows ``hub_nodes``.

    On the GPU each hub gets one threadgroup that accumulates its community
    weights in a ``tg_slots``-slot hash table in threadgroup memory (2048,
    or 8 to test the overflow path). Rows with more distinct communities
    use a device table of ``hub_size[i]`` slots (a power of two
    ``>= 2 * degree``) at offset ``hub_off[i]``; ``scratch_total`` is
    ``sum(hub_size)``.

    Returns:
        ``(target int32 [H], slack float32 [H])``.
    """
    age, pending = _active(comm.shape[0], age, pending)
    return _louvain_hub(
        rowptr, col, w, comm, k, sigma, _parity(parity), hub_nodes, hub_off, hub_size,
        age, pending, _salt(salt), float(g), int(scratch_total), int(tg_slots),
    )


def sigma_delta(old_comm: mx.array, new_comm: mx.array, k: mx.array) -> mx.array:
    """Change of the community totals when nodes move.

    ``delta[new_comm[i]] += k[i]`` and ``delta[old_comm[i]] -= k[i]`` for
    every ``i`` with ``old_comm[i] != new_comm[i]``.

    Returns:
        ``float32 [n]``.
    """
    return _sigma_delta(old_comm, new_comm, k)
