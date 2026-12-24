import itertools
import threading
import time

import numpy as np
import pytest

import mlx_cluster
from mlx_cluster import radius_cell_list


def _reference(x, y, r, bx, by, max_num_neighbors=None, exclude_self=False):
    """Brute force in float32, with the same rounding as the cell list."""
    x = x.reshape(len(x), -1)
    y = y.reshape(len(y), -1)
    pairs = []
    r2 = np.float32(r * r)
    for i in range(len(y)):
        delta = y[i][None, :] - x  # float32
        dist = delta[:, 0] * delta[:, 0]
        for d in range(1, x.shape[1]):
            dist = dist + delta[:, d] * delta[:, d]
        ok = (dist < r2) & (bx == by[i])
        if exclude_self:
            ok[i] = False
        ids = np.flatnonzero(ok)
        if max_num_neighbors is not None:
            order = np.lexsort((ids, dist[ids]))[:max_num_neighbors]
            ids = np.sort(ids[order])
        pairs += [(i, j) for j in ids]
    return np.array(pairs, dtype=np.int64).reshape(-1, 2).T


@pytest.mark.parametrize("seed", range(30))
def test_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    dims, num_graphs = int(rng.integers(1, 4)), int(rng.integers(1, 4))
    scale = float(rng.choice([1.0, 10.0, 1e3]))
    shift = float(rng.normal() * 1e4) if seed % 5 == 0 else 0.0
    n, m = int(rng.integers(1, 150)), int(rng.integers(1, 150))
    x = (rng.normal(size=(n, dims)) * scale + shift).astype(np.float32)
    bx = rng.integers(0, num_graphs, n)
    same = seed % 2 == 0
    y = x if same else (rng.normal(size=(m, dims)) * scale + shift).astype(np.float32)
    by = bx if same else rng.integers(0, num_graphs, m)
    r = scale * float(rng.choice([0.05, 0.3, 1.0, 3.0]))
    k = [None, 1, 5, 32][seed % 4]
    exclude_self = same and seed % 3 != 0

    out = radius_cell_list(x, y, r, bx, by, k, exclude_self)
    np.testing.assert_array_equal(out, _reference(x, y, r, bx, by, k, exclude_self))


@pytest.mark.parametrize("r", [1.0, 1.0001, 1.5, 2.0])
@pytest.mark.parametrize("k", [None, 32, 6, 4])
def test_lattice_ties(r, k):
    """Points at exactly r are left out; equal distances at the
    max_num_neighbors cut keep the smallest indices."""
    x = np.array(list(itertools.product(range(5), repeat=3)), dtype=np.float32)
    batch = np.zeros(len(x), dtype=np.int64)
    out = radius_cell_list(x, x, r, max_num_neighbors=k, exclude_self=True)
    np.testing.assert_array_equal(
        out, _reference(x, x, r, batch, batch, k, exclude_self=True)
    )


def test_threads_give_the_same_result():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 50, (20000, 3)).astype(np.float32)
    batch = rng.integers(0, 3, len(x))
    one = radius_cell_list(x, x, 3.0, batch, batch, 16, True, num_threads=1)
    for threads in (2, 3, 8):
        np.testing.assert_array_equal(
            radius_cell_list(x, x, 3.0, batch, batch, 16, True, num_threads=threads),
            one,
        )


def test_graphs_and_num_graphs():
    x = np.array([[0.0], [0.5], [0.2], [5.0]], dtype=np.float32)
    batch = np.array([0, 1, 0, 2])
    out = radius_cell_list(x, x, 1.0, batch, batch, exclude_self=True)
    assert out.tolist() == [[0, 2], [2, 0]]
    # points of graphs >= num_graphs are ignored
    out = radius_cell_list(x, x, 10.0, batch, batch, exclude_self=True, num_graphs=1)
    assert out.tolist() == [[0, 2], [2, 0]]


def test_empty_results():
    x = np.array([[0.0, 0.0], [5.0, 5.0]], dtype=np.float32)
    assert radius_cell_list(x, x, 1.0, exclude_self=True).shape == (2, 0)
    assert radius_cell_list(x[:0], x, 1.0).shape == (2, 0)
    assert radius_cell_list(x, x, 1.0, max_num_neighbors=0).shape == (2, 0)


def test_max_candidates():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 10, (1000, 3)).astype(np.float32)
    assert radius_cell_list(x, x, 1.0, max_candidates=100) is None
    assert radius_cell_list(x, x, 1.0, max_candidates=10**9) is not None


def test_accepts_mlx_and_1d_arrays():
    import mlx.core as mx

    x = mx.array([0.0, 0.4, 3.0])
    out = radius_cell_list(x, x, 0.5, exclude_self=True)
    assert out.tolist() == [[0, 1], [1, 0]]


def test_errors():
    x = np.zeros((3, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="1 to 3 coordinates"):
        radius_cell_list(x, x, 1.0)
    y = np.zeros((3, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="same number of coordinates"):
        radius_cell_list(y, y[:, :1], 1.0)
    with pytest.raises(ValueError, match="positive and finite"):
        radius_cell_list(y, y, 0.0)
    with pytest.raises(ValueError, match="one entry per point"):
        radius_cell_list(y, y, 1.0, batch_x=[0, 0])


def test_releases_the_gil():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 100, (300000, 3)).astype(np.float32)
    ticks = []
    stop = threading.Event()

    def tick():
        while not stop.is_set():
            ticks.append(1)
            time.sleep(0.001)

    thread = threading.Thread(target=tick)
    thread.start()
    time.sleep(0.01)
    before = len(ticks)
    radius_cell_list(x, x, 3.0, max_num_neighbors=32, num_threads=1)
    during = len(ticks) - before
    stop.set()
    thread.join()
    assert during > 5


def test_exported():
    assert mlx_cluster.radius_cell_list is radius_cell_list
