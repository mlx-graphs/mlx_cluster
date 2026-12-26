"""Neighbor searches on point clouds."""

from typing import Optional

import numpy as np

from ._ext import _radius_cell_list


def _points(points) -> np.ndarray:
    points = np.asarray(points)
    if points.ndim == 1:
        points = points.reshape(-1, 1)
    return np.ascontiguousarray(points, dtype=np.float32)


def _batch(batch, num_points: int, name: str) -> np.ndarray:
    if batch is None:
        return np.zeros(num_points, dtype=np.int64)
    batch = np.ascontiguousarray(np.asarray(batch).reshape(-1), dtype=np.int64)
    if batch.size != num_points:
        raise ValueError(
            f"{name} must have one entry per point (got {batch.size} entries "
            f"for {num_points} points)"
        )
    return batch


def radius_cell_list(
    x,
    y,
    r: float,
    batch_x=None,
    batch_y=None,
    max_num_neighbors: Optional[int] = None,
    exclude_self: bool = False,
    num_graphs: Optional[int] = None,
    max_candidates: Optional[int] = None,
    num_threads: int = 0,
) -> Optional[np.ndarray]:
    """Finds for each point of ``y`` the points of ``x`` within distance ``r``.

    Space is cut into cells of side ``r`` (per graph), and each query is only
    compared with the points of its own and adjacent cells, so the cost grows
    about linearly with the number of points. Runs on the CPU, on several
    threads, without holding the GIL.

    The squared distances are computed in float32 like
    ``((y[i] - x[j]) ** 2).sum()`` and compared with ``r * r`` rounded to
    float32, so the result is the same as a brute-force search in float32.

    Args:
        x: Points to search in, of shape ``[N, D]`` with ``D`` in 1..3.
        y: Query points, of shape ``[M, D]``.
        r: The radius. Points at a distance strictly smaller than ``r`` match.
        batch_x: Graph of each point of ``x``, of shape ``[N]``. Default:
            ``None`` (a single graph).
        batch_y: Graph of each point of ``y``, of shape ``[M]``. Default:
            ``None`` (a single graph).
        max_num_neighbors: The maximum number of neighbors of each query; the
            closest ones are kept, the smallest index first among equal
            distances. ``None`` for no limit. Default: ``None``
        exclude_self: If ``True``, the pairs ``(i, i)`` are left out (for
            ``x`` and ``y`` being the same points). Default: ``False``
        num_graphs: Number of graphs; points of other graphs are ignored.
            Default: ``None`` (inferred from the batch vectors).
        max_candidates: Return ``None`` instead of searching if more than this
            many pairs would be compared (e.g. ``r`` as large as the graphs).
            Default: ``None`` (no limit).
        num_threads: Number of threads. Default: ``0`` (up to 8, depending on
            the machine and the size of the search).

    Returns:
        An array of shape ``[2, num_pairs]`` (int64) with the index of each
        query point of ``y`` and the index of its neighbor in ``x``, sorted by
        query then by neighbor index; or ``None`` (see ``max_candidates``).

    Example:

    .. code-block:: python

        import numpy as np
        import mlx_cluster

        x = np.array([[0.0, 0.0], [0.5, 0.0], [3.0, 0.0]], dtype=np.float32)
        mlx_cluster.radius_cell_list(x, x, 1.0, exclude_self=True)
        # array([[0, 1], [1, 0]])
    """
    x, y = _points(x), _points(y)
    if x.shape[1] != y.shape[1]:
        raise ValueError(
            f"x and y must have the same number of coordinates ({x.shape[1]} "
            f"!= {y.shape[1]})"
        )
    batch_x = _batch(batch_x, x.shape[0], "batch_x")
    batch_y = _batch(batch_y, y.shape[0], "batch_y")
    if num_graphs is None:
        num_graphs = int(max(batch_x.max(initial=-1), batch_y.max(initial=-1))) + 1
    out = _radius_cell_list(
        x,
        y,
        batch_x,
        batch_y,
        int(num_graphs),
        float(r),
        -1 if max_num_neighbors is None else int(max_num_neighbors),
        bool(exclude_self),
        -1 if max_candidates is None else int(max_candidates),
        int(num_threads),
    )
    if out is None:
        return None
    return np.stack(out)
