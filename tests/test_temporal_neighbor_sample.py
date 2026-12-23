"""Tests for mlx_cluster.temporal_neighbor_sample.

Self-contained: only numpy + mlx. The deterministic cases (all neighbors,
"last") are compared exactly with a plain-Python reference sampler; the
random ones are checked for their invariants and their distribution.
"""

import itertools
import threading
import time

import mlx.core as mx
import numpy as np
import pytest

from mlx_cluster import TemporalSamplerOutput, temporal_neighbor_sample


# ----------------------------------------------------------------- helpers
def build_csc(src, dst, num_nodes, edge_time=None):
    """CSC by target, every column sorted by time (ties keep edge order)."""
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    if edge_time is None:
        perm = np.argsort(dst, kind="stable")
    else:
        perm = np.lexsort((np.asarray(edge_time), dst))
    colptr = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(dst, minlength=num_nodes), out=colptr[1:])
    csc_time = None if edge_time is None else np.asarray(edge_time)[perm]
    return colptr, src[perm], csc_time


def reference(colptr, row, seeds, num_neighbors, seed_time, csc_time, last):
    """Plain-Python disjoint sampler for the deterministic cases."""
    nodes, batch = [int(s) for s in seeds], list(range(len(seeds)))
    local = {(b, int(n)): b for b, n in enumerate(seeds)}
    frontier = [(b, int(n), b) for b, n in enumerate(seeds)]
    rows, cols, edges = [], [], []
    num_nodes, num_edges = [len(seeds)], []
    for k in num_neighbors:
        new_frontier, sampled = [], 0
        for loc, node, b in frontier:
            start, end = int(colptr[node]), int(colptr[node + 1])
            if seed_time is not None:
                while end > start and csc_time[end - 1] > seed_time[b]:
                    end -= 1
            if last and k >= 0:
                start = max(start, end - k)
            for pos in range(start, end):
                key = (b, int(row[pos]))
                if key not in local:
                    local[key] = len(nodes)
                    nodes.append(key[1])
                    batch.append(b)
                    new_frontier.append((local[key], key[1], b))
                rows.append(local[key])
                cols.append(loc)
                edges.append(pos)
                sampled += 1
        num_nodes.append(len(new_frontier))
        num_edges.append(sampled)
        frontier = new_frontier
    return nodes, batch, rows, cols, edges, num_nodes, num_edges


def as_lists(out):
    return tuple(np.asarray(v).tolist() for v in out)


def random_graph(rng, num_nodes, num_edges, time_kind):
    src = rng.integers(0, num_nodes, num_edges)
    dst = rng.integers(0, num_nodes, num_edges)
    edge_time = {
        None: None,
        "int": rng.integers(0, 30, num_edges),
        "float": rng.random(num_edges) * 30,
    }[time_kind]
    return build_csc(src, dst, num_nodes, edge_time)


# ------------------------------------------------------- exact (no randomness)
def test_docstring_example():
    out = temporal_neighbor_sample(
        np.array([0, 2, 3, 3]), np.array([1, 2, 0]), np.array([0]), [-1]
    )
    assert isinstance(out, TemporalSamplerOutput)
    assert out.node.tolist() == [0, 1, 2]
    assert out.row.tolist() == [1, 2]
    assert out.col.tolist() == [0, 0]
    assert out.num_sampled_nodes == [1, 2]
    assert out.num_sampled_edges == [2]


def test_disjoint_repeated_seeds():
    # 0 <- {1, 2}, 1 <- {0}: both seeds get their own copy of the subgraph
    colptr, row = np.array([0, 2, 3, 3]), np.array([1, 2, 0])
    out = temporal_neighbor_sample(colptr, row, np.array([0, 0]), [-1, -1])
    assert out.node.tolist() == [0, 0, 1, 2, 1, 2]
    assert out.batch.tolist() == [0, 1, 0, 0, 1, 1]
    assert out.num_sampled_nodes == [2, 4, 0]
    assert out.num_sampled_edges == [4, 2]


@pytest.mark.parametrize("time_kind", [None, "int", "float"])
@pytest.mark.parametrize("mode", ["all", "last"])
def test_matches_reference(time_kind, mode):
    rng = np.random.default_rng(0)
    for case in range(150):
        num_nodes = int(rng.integers(1, 60))
        colptr, row, csc_time = random_graph(
            rng, num_nodes, int(rng.integers(0, 400)), time_kind
        )
        seeds = rng.integers(0, num_nodes, int(rng.integers(0, 12)))
        seed_time = None
        if time_kind is not None:  # also mix int seed times with float edges
            seed_time = rng.integers(0, 35, seeds.size)
        hops = int(rng.integers(1, 5))
        if mode == "all":
            fanout = [-1] * hops
        else:
            fanout = [int(k) for k in rng.integers(0, 5, hops)]
        out = temporal_neighbor_sample(
            colptr, row, seeds, fanout, seed_time, csc_time,
            temporal_strategy="uniform" if mode == "all" else "last",
            seed=case,
        )  # fmt: skip
        ref = reference(colptr, row, seeds, fanout, seed_time, csc_time,
                        last=mode == "last")  # fmt: skip
        assert as_lists(out) == ref, f"case {case}, fanout {fanout}"


def test_keeps_all_when_degree_at_most_k():
    rng = np.random.default_rng(1)
    colptr, row, csc_time = random_graph(rng, 40, 200, "int")
    k = int(np.diff(colptr).max())
    seeds = rng.integers(0, 40, 8)
    seed_time = rng.integers(0, 35, 8)
    out = temporal_neighbor_sample(colptr, row, seeds, [k, k], seed_time, csc_time)
    ref = reference(colptr, row, seeds, [k, k], seed_time, csc_time, last=False)
    assert as_lists(out) == ref


def test_time_used_only_with_both_arrays():
    colptr, row, csc_time = build_csc([1, 2], [0, 0], 3, edge_time=[5, 9])
    seeds = np.array([0])
    early = temporal_neighbor_sample(colptr, row, seeds, [-1], np.array([6]), csc_time)
    assert early.edge.tolist() == [0]  # time 9 is later than the seed
    ignored = temporal_neighbor_sample(colptr, row, seeds, [-1], np.array([6]), None)
    assert ignored.edge.tolist() == [0, 1]


def test_accepts_mlx_arrays_and_lists():
    colptr, row = np.array([0, 2, 3, 3]), np.array([1, 2, 0])
    a = temporal_neighbor_sample(colptr, row, np.array([0, 1]), [-1, -1])
    b = temporal_neighbor_sample(mx.array(colptr), mx.array(row), [0, 1], [-1, -1])
    assert as_lists(a) == as_lists(b)


def test_empty_seeds_and_isolated_nodes():
    colptr, row = np.array([0, 0, 1]), np.array([0])  # 0 has no in-edges
    out = temporal_neighbor_sample(colptr, row, np.array([], dtype=np.int64), [3])
    assert out.node.tolist() == [] and out.num_sampled_nodes == [0, 0]
    out = temporal_neighbor_sample(colptr, row, np.array([0]), [3, 3])
    assert out.node.tolist() == [0] and out.num_sampled_edges == [0, 0]


# ----------------------------------------------------------------- random
@pytest.mark.parametrize("replace", [False, True])
def test_random_invariants(replace):
    rng = np.random.default_rng(2)
    colptr, row, csc_time = random_graph(rng, 300, 6000, "int")
    seeds = rng.integers(0, 300, 64)
    seed_time = rng.integers(0, 35, 64)
    k = 4
    out = temporal_neighbor_sample(colptr, row, seeds, [k, k], seed_time,
                                   csc_time, replace=replace, seed=3)  # fmt: skip
    node, batch = out.node, out.batch
    # every edge: CSC position of an in-edge of its target, valid in time,
    # between two nodes of the same seed
    assert (row[out.edge] == node[out.row]).all()
    targets = node[out.col]
    assert ((colptr[targets] <= out.edge) & (out.edge < colptr[targets + 1])).all()
    assert (csc_time[out.edge] <= seed_time[batch[out.col]]).all()
    assert (batch[out.row] == batch[out.col]).all()
    # nodes are unique per seed
    assert len(set(zip(batch.tolist(), node.tolist()))) == node.size
    # at most k per target node and hop; no repeated position without replace
    hop_start = 0
    for e in out.num_sampled_edges:
        cols = out.col[hop_start : hop_start + e]
        assert np.bincount(cols).max(initial=0) <= k
        if not replace:
            hop_edges = out.edge[hop_start : hop_start + e].tolist()
            pairs = list(zip(cols.tolist(), hop_edges))
            assert len(set(pairs)) == len(pairs)
        hop_start += e


def _star(degree, valid):
    """Node 0 with `degree` in-neighbors at times 0..degree-1; seed time
    `valid - 1` leaves `valid` of them."""
    colptr = np.array([0, degree] + [degree] * degree)
    row = np.arange(1, degree + 1)
    return colptr, row, np.arange(degree), valid - 1


def test_uniform_without_replacement_distribution():
    colptr, row, csc_time, t = _star(14, 10)
    seeds = np.zeros(4000, dtype=np.int64)
    draws = np.concatenate([
        temporal_neighbor_sample(colptr, row, seeds, [3], np.full(4000, t),
                                 csc_time, seed=s).edge.reshape(-1, 3)
        for s in range(10)
    ])  # fmt: skip
    assert (draws < 10).all()  # never later than the seed
    assert all(len(set(r)) == 3 for r in draws)
    singles = np.bincount(draws.ravel(), minlength=10) / len(draws)
    np.testing.assert_allclose(singles, 0.3, atol=0.015)
    pairs = np.zeros(45)
    index = {p: i for i, p in enumerate(itertools.combinations(range(10), 2))}
    for r in draws:
        for p in itertools.combinations(sorted(r.tolist()), 2):
            pairs[index[p]] += 1
    np.testing.assert_allclose(pairs / len(draws), 3 * 2 / 90, atol=0.008)


def test_uniform_with_replacement_distribution():
    colptr, row, csc_time, t = _star(14, 10)
    seeds = np.zeros(4000, dtype=np.int64)
    out = temporal_neighbor_sample(colptr, row, seeds, [5], np.full(4000, t),
                                   csc_time, replace=True, seed=0)  # fmt: skip
    assert out.edge.size == 4000 * 5 and (out.edge < 10).all()
    np.testing.assert_allclose(np.bincount(out.edge, minlength=10) / out.edge.size,
                               0.1, atol=0.01)  # fmt: skip


def test_seed_reproducibility():
    rng = np.random.default_rng(4)
    colptr, row, csc_time = random_graph(rng, 200, 4000, "int")
    seeds, seed_time = rng.integers(0, 200, 32), rng.integers(0, 35, 32)

    def run(**kw):
        out = temporal_neighbor_sample(
            colptr, row, seeds, [3, 3], seed_time, csc_time, **kw
        )
        return as_lists(out)

    assert run(seed=1) == run(seed=1)
    assert run(seed=1) != run(seed=2)
    mx.random.seed(5)
    a = run()
    mx.random.seed(5)
    assert run() == a


# ----------------------------------------------------------------- errors
def test_errors():
    colptr, row = np.array([0, 2, 3, 3]), np.array([1, 2, 0])
    with pytest.raises(ValueError, match="temporal_strategy"):
        temporal_neighbor_sample(colptr, row, [0], [1], temporal_strategy="first")
    with pytest.raises(IndexError, match="out of range"):
        temporal_neighbor_sample(colptr, row, [3], [1])
    with pytest.raises(ValueError, match="one entry per seed"):
        temporal_neighbor_sample(colptr, row, [0, 1], [1], np.array([1]),
                                 np.array([0, 0, 0]))  # fmt: skip
    with pytest.raises(ValueError, match="one entry per CSC entry"):
        temporal_neighbor_sample(colptr, row, [0], [1], np.array([1]),
                                 np.array([0, 0]))  # fmt: skip
    with pytest.raises(ValueError, match="colptr"):
        temporal_neighbor_sample(np.array([0, 2, 5]), row, [0], [1])


def test_releases_the_gil():
    """A pure-Python thread keeps running while the sampler works."""
    rng = np.random.default_rng(6)
    colptr, row, csc_time = random_graph(rng, 50_000, 1_000_000, "int")
    seeds, seed_time = rng.integers(0, 50_000, 256), rng.integers(10, 30, 256)
    ticks, stop = [0], threading.Event()

    def spin():
        while not stop.is_set():
            ticks[0] += 1

    thread = threading.Thread(target=spin)
    thread.start()
    time.sleep(0.05)
    before = ticks[0]
    start = time.perf_counter()
    while time.perf_counter() - start < 0.3:
        temporal_neighbor_sample(colptr, row, seeds, [10, 10], seed_time, csc_time)
    during = ticks[0] - before
    stop.set()
    thread.join()
    assert during > 1000  # the thread was not blocked for the whole time
