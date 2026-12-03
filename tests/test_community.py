"""Correctness tests for the Louvain kernels (mlx_cluster.community).

Every op is checked against a plain NumPy reference, on CPU and, when
available, GPU. Edge weights are small integers so all sums are exact and
ties are real ties.
"""

import mlx.core as mx
import numpy as np
import pytest

from mlx_cluster.community import (
    louvain_hub,
    louvain_move,
    segment_starts,
    segment_sum,
    sigma_delta,
)

DEVICES = [mx.cpu] + ([mx.gpu] if mx.is_available(mx.gpu) else [])
TIE_MULT = 2654435761


@pytest.fixture(params=DEVICES, ids=lambda d: str(d))
def device(request):
    old = mx.default_device()
    mx.set_default_device(request.param)
    yield request.param
    mx.set_default_device(old)


def random_level(n, num_edges, seed=0, hubs=0, hub_degree=0):
    """Symmetric weighted CSR graph (int weights) plus a random partition."""
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n, num_edges)
    dst = rng.integers(0, n, num_edges)
    for h in range(hubs):
        nb = rng.choice(n, size=hub_degree, replace=False)
        src = np.concatenate([src, np.full(hub_degree, h)])
        dst = np.concatenate([dst, nb])
    keep = src != dst
    src, dst = src[keep], dst[keep]
    a, b = np.concatenate([src, dst]), np.concatenate([dst, src])
    key = np.unique(a.astype(np.int64) * n + b)
    a, b = (key // n).astype(np.int32), (key % n).astype(np.int32)
    # integer weights in 1..3, symmetric: w(a, b) = w(b, a)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    w = (((lo.astype(np.int64) * 7919 + hi) % 3) + 1).astype(np.float32)
    rowptr = np.zeros(n + 1, np.int32)
    np.add.at(rowptr, a + 1, 1)
    rowptr = np.cumsum(rowptr).astype(np.int32)
    k = np.zeros(n, np.float32)
    np.add.at(k, a, w)
    comm = rng.integers(0, max(n // 4, 1), n).astype(np.int32)
    sigma = np.zeros(n, np.float32)
    np.add.at(sigma, comm, k)
    two_m = float(k.sum())
    return rowptr, b, w, comm, k, sigma, 1.0 / max(two_m, 1.0)


def ref_propose(rowptr, col, w, comm, k, sigma, par, g, salt, nodes, age, pending):
    out = []
    for u in nodes:
        b, e = rowptr[u], rowptr[u + 1]
        own = comm[u]
        nbrs = col[b:e]
        act = pending[u] != 0 or age[u] < 2 or bool(np.any(age[nbrs] < 2))
        if not act:
            out.append(own)
            continue
        wc = {}
        for v, x in zip(nbrs, w[b:e]):
            if v != u:
                wc[comm[v]] = wc.get(comm[v], 0.0) + float(x)
        ku = np.float32(k[u])
        stay = np.float32(wc.pop(own, 0.0)) - np.float32(g) * ku * (sigma[own] - ku)
        best, best_c, best_h = -np.inf, None, None
        for c, x in wc.items():
            s = np.float32(x) - np.float32(g) * ku * sigma[c]
            h = (int(c) * TIE_MULT + int(salt)) & 0xFFFFFFFF
            if s > best or (s == best and h < best_h):
                best, best_c, best_h = s, c, h
        eps = 1e-6 * (abs(stay) + 1e-6)
        side = best_c is not None and (best_c < own if par == 0 else best_c > own)
        out.append(best_c if side and best > stay + eps else own)
    return np.array(out, np.int32)


def to_mx(*arrays):
    return [mx.array(a) for a in arrays]


def test_segment_starts_and_sum(device):
    rng = np.random.default_rng(1)
    idx = np.sort(rng.integers(0, 50, 400)).astype(np.int32)
    flag = np.r_[True, idx[1:] != idx[:-1]]
    start = segment_starts(mx.array(idx), mx.array(flag), 60, idx.size)
    expected = np.full(60, idx.size, np.int32)
    expected[idx[flag]] = np.nonzero(flag)[0]
    np.testing.assert_array_equal(np.array(start), expected)

    vals = rng.standard_normal(400).astype(np.float32)
    s = np.nonzero(flag)[0].astype(np.int32)
    e = np.r_[s[1:], idx.size].astype(np.int32)
    sums = segment_sum(*to_mx(vals, s, e))
    np.testing.assert_allclose(
        np.array(sums), [vals[a:b].sum() for a, b in zip(s, e)], rtol=1e-5, atol=1e-5
    )


def test_segment_ops_empty(device):
    start = segment_starts(mx.zeros((0,), mx.int32), mx.zeros((0,), mx.bool_), 3, 0)
    np.testing.assert_array_equal(np.array(start), [0, 0, 0])
    sums = segment_sum(mx.zeros((0,)), mx.zeros((0,), mx.int32), mx.zeros((0,), mx.int32))
    assert sums.shape == (0,)


def test_sigma_delta(device):
    rng = np.random.default_rng(2)
    old = rng.integers(0, 20, 300).astype(np.int32)
    new = np.where(rng.random(300) < 0.3, rng.integers(0, 20, 300), old).astype(np.int32)
    k = rng.integers(1, 5, 300).astype(np.float32)
    ref = np.zeros(300, np.float32)
    moved = old != new
    np.add.at(ref, new[moved], k[moved])
    np.add.at(ref, old[moved], -k[moved])
    np.testing.assert_allclose(np.array(sigma_delta(*to_mx(old, new, k))), ref)


@pytest.mark.parametrize("par", [0, 1])
@pytest.mark.parametrize("salt", [0, 12345, 2**31 - 7])
def test_louvain_move_matches_reference(device, par, salt):
    rowptr, col, w, comm, k, sigma, g = random_level(400, 1500, seed=par + salt % 7)
    n = comm.size
    age = np.zeros(n, np.int32)
    pending = np.zeros(n, np.int32)
    target, slack = louvain_move(
        *to_mx(rowptr, col, w, comm, k, sigma), par, g, 10_000, salt=salt
    )
    ref = ref_propose(rowptr, col, w, comm, k, sigma, par, g, salt, range(n), age, pending)
    np.testing.assert_array_equal(np.array(target), ref)
    moved = ref != comm
    assert np.all(np.array(slack)[moved] > 0) and np.all(np.array(slack)[~moved] == 0)


def test_louvain_move_marks_hubs_and_skips_inactive(device):
    rowptr, col, w, comm, k, sigma, g = random_level(300, 900, seed=3, hubs=2, hub_degree=120)
    n = comm.size
    rng = np.random.default_rng(4)
    age = np.where(rng.random(n) < 0.05, 0, 5).astype(np.int32)
    pending = (rng.random(n) < 0.05).astype(np.int32)
    target, _ = louvain_move(
        *to_mx(rowptr, col, w, comm, k, sigma), 0, g, 64, age=mx.array(age),
        pending=mx.array(pending), salt=99,
    )
    target = np.array(target)
    deg = np.diff(rowptr)
    assert np.all(target[deg > 64] == -2)
    small = np.nonzero(deg <= 64)[0]
    ref = ref_propose(rowptr, col, w, comm, k, sigma, 0, g, 99, small, age, pending)
    np.testing.assert_array_equal(target[small], ref)


@pytest.mark.parametrize("tg_slots", [2048, 8])
def test_louvain_hub_matches_reference(device, tg_slots):
    rowptr, col, w, comm, k, sigma, g = random_level(2000, 3000, seed=5, hubs=3, hub_degree=600)
    comm = np.arange(comm.size, dtype=np.int32)  # many distinct communities
    sigma = k.copy()
    n = comm.size
    hubs = np.array([0, 1, 2], np.int32)
    deg = np.diff(rowptr)[hubs]
    size = (1 << np.ceil(np.log2(2 * deg)).astype(int)).astype(np.int32)
    off = np.r_[0, np.cumsum(size)[:-1]].astype(np.int32)
    for par in (0, 1):
        target, _ = louvain_hub(
            *to_mx(rowptr, col, w, comm, k, sigma), par, g, *to_mx(hubs, off, size),
            int(size.sum()), tg_slots=tg_slots, salt=7,
        )
        zeros = np.zeros(n, np.int32)
        ref = ref_propose(rowptr, col, w, comm, k, sigma, par, g, 7, hubs, zeros, zeros)
        np.testing.assert_array_equal(np.array(target), ref)


def test_louvain_hub_equals_move_without_threshold(device):
    rowptr, col, w, comm, k, sigma, g = random_level(500, 2000, seed=6, hubs=4, hub_degree=300)
    hubs = np.arange(4, dtype=np.int32)
    deg = np.diff(rowptr)[hubs]
    size = (1 << np.ceil(np.log2(2 * deg)).astype(int)).astype(np.int32)
    off = np.r_[0, np.cumsum(size)[:-1]].astype(np.int32)
    a, _ = louvain_move(*to_mx(rowptr, col, w, comm, k, sigma), 1, g, 10**9, salt=3)
    b, _ = louvain_hub(
        *to_mx(rowptr, col, w, comm, k, sigma), 1, g, *to_mx(hubs, off, size),
        int(size.sum()), salt=3,
    )
    np.testing.assert_array_equal(np.array(a)[:4], np.array(b))
