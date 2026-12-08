"""Correctness tests for gatv2_attention (fused GATv2 scores, softmax and
weighted sum).

The forward pass is checked against a float64 NumPy reference (scores,
segment softmax, weighted sum) and against the unfused mlx_cluster pipeline
(gatv2_scores, softmax, spmm_csr per head); the gradients against mx.grad of
an MLX-operations reference. Every case runs on CPU and, when available, GPU.
"""

import mlx.core as mx
import numpy as np
import pytest

from mlx_cluster import coo_to_csr, gatv2_attention, gatv2_scores, spmm_csr

DEVICES = [mx.cpu] + ([mx.gpu] if mx.is_available(mx.gpu) else [])
ATOL = 1e-4
RTOL = 1e-4


@pytest.fixture(params=DEVICES, ids=lambda d: str(d))
def device(request):
    old = mx.default_device()
    mx.set_default_device(request.param)
    yield request.param
    mx.set_default_device(old)


def assert_close(a, b, atol=ATOL, rtol=RTOL):
    np.testing.assert_allclose(np.array(a), np.array(b), atol=atol, rtol=rtol)


def np_reference(row, col, x_dst, x_src, att, slope=0.2, skip=None):
    """float64: scores, softmax over each destination's edges, weighted sum.
    Returns (out, row_max, row_sum)."""
    row, col = np.array(row), np.array(col)
    xd = np.array(x_dst, dtype=np.float64)
    xs = np.array(x_src, dtype=np.float64)
    at = np.array(att, dtype=np.float64)
    n, heads = xd.shape[0], xd.shape[1]
    z = xs[col] + xd[row]
    s = (np.where(z > 0, z, slope * z) * at).sum(-1)  # [E, H]
    keep = np.ones(len(row), bool) if skip is None else ~np.array(skip)
    m = np.full((n, heads), -np.inf)
    np.maximum.at(m, row[keep], s[keep])
    p = np.zeros_like(s)
    p[keep] = np.exp(s[keep] - m[row[keep]])
    total = np.zeros((n, heads))
    np.add.at(total, row, p)
    w = p / np.where(total > 0, total, 1.0)[row]
    out = np.zeros_like(xd)
    np.add.at(out, row, w[..., None] * xs[col])
    return out, m, total


def random_graph(num_dst, num_src, num_edges, seed=0):
    rng = np.random.default_rng(seed)
    row = mx.array(rng.integers(0, num_dst, num_edges))
    col = mx.array(rng.integers(0, num_src, num_edges))
    return row, col


def features(num_dst, num_src, heads, channels, seed=0, scale=1.0):
    k = mx.random.split(mx.random.key(seed), 3)
    x_dst = scale * mx.random.normal((num_dst, heads, channels), key=k[0])
    x_src = scale * mx.random.normal((num_src, heads, channels), key=k[1])
    att = mx.random.normal((heads, channels), key=k[2])
    return x_dst, x_src, att


def check(row, col, x_dst, x_src, att, slope=0.2, skip=None, **tol):
    csr = coo_to_csr(row, col, x_dst.shape[0], num_cols=x_src.shape[0])
    out, row_max, row_sum = gatv2_attention(
        x_dst, x_src, att, slope, csr=csr, skip=skip, return_stats=True
    )
    ref_out, ref_max, ref_sum = np_reference(row, col, x_dst, x_src, att, slope, skip)
    assert out.shape == x_dst.shape
    assert_close(out, ref_out, **tol)
    assert_close(row_max, ref_max, **tol)
    assert_close(row_sum, ref_sum, **tol)
    return out


@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("channels", [1, 7, 16, 32, 33, 64, 77, 128])
def test_matches_reference(device, heads, channels):
    """1, 2 and 4 channels per lane, with lanes past the channel count."""
    row, col = random_graph(40, 40, 400)
    check(row, col, *features(40, 40, heads, channels))


@pytest.mark.parametrize("slope", [0.0, 0.2, 1.0])
def test_slopes(device, slope):
    row, col = random_graph(30, 30, 200, seed=1)
    check(row, col, *features(30, 30, 2, 16, seed=1), slope=slope)


def test_bipartite(device):
    row, col = random_graph(20, 50, 300, seed=2)
    check(row, col, *features(20, 50, 2, 32, seed=2))


def test_isolated_destinations_get_zero(device):
    row, col = random_graph(50, 50, 20, seed=3)  # most rows have no edges
    out = check(row, col, *features(50, 50, 2, 8, seed=3))
    has_edges = np.zeros(50, bool)
    has_edges[np.array(row)] = True
    assert np.all(np.array(out)[~has_edges] == 0)


def test_duplicate_edges(device):
    row = mx.array([0, 0, 0, 1, 1, 2])
    col = mx.array([1, 1, 2, 0, 0, 2])
    check(row, col, *features(3, 3, 2, 8, seed=4))


def test_hub_node(device):
    """One destination with thousands of edges (walked by one SIMD group)."""
    rng = np.random.default_rng(5)
    row = np.concatenate([np.zeros(5000, np.int64), rng.integers(0, 64, 500)])
    col = rng.integers(0, 64, len(row))
    check(mx.array(row), mx.array(col), *features(64, 64, 4, 32, seed=5))


def test_large_scores_are_stable(device):
    """Scores in the thousands: the online softmax must not overflow."""
    row, col = random_graph(30, 30, 300, seed=6)
    x_dst, x_src, att = features(30, 30, 2, 32, seed=6, scale=60.0)
    out = check(row, col, x_dst, x_src, att, atol=1e-3, rtol=1e-3)
    assert np.all(np.isfinite(np.array(out)))


def test_skip(device):
    row, col = random_graph(30, 30, 300, seed=7)
    skip = mx.array(np.random.default_rng(7).random(300) < 0.3)
    check(row, col, *features(30, 30, 2, 32, seed=7), skip=skip)


def test_skip_every_edge_of_a_row(device):
    row = mx.array([0, 0, 1, 1, 2])
    col = mx.array([1, 2, 0, 2, 0])
    skip = mx.array([True, True, False, True, False])
    out = check(row, col, *features(3, 3, 2, 8, seed=8), skip=skip)
    assert np.all(np.array(out)[0] == 0)


def test_two_dimensional_inputs(device):
    row, col = random_graph(20, 20, 150, seed=9)
    x_dst, x_src, att = features(20, 20, 1, 16, seed=9)
    csr = coo_to_csr(row, col, 20, num_cols=20)
    out = gatv2_attention(x_dst[:, 0], x_src[:, 0], att[0], csr=csr)
    ref, _, _ = np_reference(row, col, x_dst, x_src, att)
    assert out.shape == (20, 16)
    assert_close(out, ref[:, 0])


def test_att_with_leading_axis(device):
    row, col = random_graph(20, 20, 150, seed=10)
    x_dst, x_src, att = features(20, 20, 4, 8, seed=10)
    csr = coo_to_csr(row, col, 20, num_cols=20)
    a = gatv2_attention(x_dst, x_src, att, csr=csr)
    b = gatv2_attention(x_dst, x_src, att[None], csr=csr)
    assert_close(a, b, atol=0, rtol=0)


def test_more_than_128_channels_uses_the_fallback(device):
    row, col = random_graph(20, 20, 150, seed=11)
    check(row, col, *features(20, 20, 2, 160, seed=11))


def test_no_edges(device):
    row = mx.array(np.zeros(0, np.int64))
    col = mx.array(np.zeros(0, np.int64))
    x_dst, x_src, att = features(5, 5, 2, 8)
    csr = coo_to_csr(row, col, 5, num_cols=5)
    out, row_max, row_sum = gatv2_attention(
        x_dst, x_src, att, csr=csr, return_stats=True
    )
    assert np.all(np.array(out) == 0)
    assert np.all(np.isneginf(np.array(row_max)))
    assert np.all(np.array(row_sum) == 0)


def test_matches_unfused_pipeline(device):
    """Same result as what GATv2Conv runs today: gatv2_scores, a segment
    softmax, then spmm_csr per head."""
    n, heads, channels = 200, 4, 32
    row, col = random_graph(n, n, 3000, seed=12)
    x_dst, x_src, att = features(n, n, heads, channels, seed=12)
    csr = coo_to_csr(row, col, n, num_cols=n)

    s = gatv2_scores(row, col, x_dst, x_src, att, 0.2, csr=csr)  # [E, H]
    m = mx.full((n, heads), -float("inf")).at[row].maximum(s)
    p = mx.exp(s - m[row])
    w = p / mx.zeros((n, heads)).at[row].add(p)[row]
    w = w[csr.perm]  # CSR order
    unfused = mx.stack(
        [spmm_csr(csr.rowptr, csr.col, x_src[:, h], w[:, h]) for h in range(heads)],
        axis=1,
    )
    assert_close(gatv2_attention(x_dst, x_src, att, csr=csr), unfused)


def test_deterministic(device):
    row, col = random_graph(100, 100, 2000, seed=13)
    x_dst, x_src, att = features(100, 100, 4, 32, seed=13)
    csr = coo_to_csr(row, col, 100, num_cols=100)
    a = gatv2_attention(x_dst, x_src, att, csr=csr)
    b = gatv2_attention(x_dst, x_src, att, csr=csr)
    assert np.array_equal(np.array(a), np.array(b))


def mlx_reference(row, col, x_dst, x_src, att, slope=0.2, skip=None):
    """Differentiable reference with MLX operations (gathers + scatters)."""
    n, heads = x_dst.shape[0], x_dst.shape[1]
    src = x_src[col]
    z = src + x_dst[row]
    s = (mx.where(z > 0, z, slope * z) * att).sum(-1)
    if skip is not None:
        s = mx.where(skip[:, None], -float("inf"), s)
    m = mx.stop_gradient(mx.full((n, heads), -float("inf")).at[row].maximum(s))
    p = mx.exp(s - m[row])
    if skip is not None:
        p = mx.where(skip[:, None], 0.0, p)
    total = mx.zeros((n, heads)).at[row].add(p)
    w = p / mx.where(total > 0, total, 1.0)[row]
    return mx.zeros(x_dst.shape).at[row].add(w[..., None] * src)


def check_grads(row, col, x_dst, x_src, att, slope=0.2, skip=None, atol=1e-3, rtol=1e-3):
    csr = coo_to_csr(row, col, x_dst.shape[0], num_cols=x_src.shape[0])
    cot = mx.random.normal(x_dst.shape, key=mx.random.key(11))

    def fused(x_dst, x_src, att):
        return (gatv2_attention(x_dst, x_src, att, slope, csr=csr, skip=skip) * cot).sum()

    def ref(x_dst, x_src, att):
        return (mlx_reference(row, col, x_dst, x_src, att, slope, skip) * cot).sum()

    got = mx.grad(fused, argnums=(0, 1, 2))(x_dst, x_src, att)
    want = mx.grad(ref, argnums=(0, 1, 2))(x_dst, x_src, att)
    for name, a, b in zip(("x_dst", "x_src", "att"), got, want):
        assert a.shape == b.shape, name
        assert_close(a, b, atol=atol, rtol=rtol)


@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("channels", [1, 7, 32, 33, 64, 128])
def test_gradients_match_reference(device, heads, channels):
    row, col = random_graph(40, 40, 400, seed=20)
    check_grads(row, col, *features(40, 40, heads, channels, seed=20))


@pytest.mark.parametrize("slope", [0.0, 0.2, 1.0])
def test_gradients_slopes(device, slope):
    row, col = random_graph(30, 30, 200, seed=21)
    check_grads(row, col, *features(30, 30, 2, 16, seed=21), slope=slope)


def test_gradients_bipartite_and_isolated(device):
    row, col = random_graph(25, 60, 120, seed=22)  # many empty rows and sources
    check_grads(row, col, *features(25, 60, 2, 32, seed=22))


def test_gradients_hub_node(device):
    rng = np.random.default_rng(23)
    row = np.concatenate([np.zeros(3000, np.int64), rng.integers(0, 64, 400)])
    col = rng.integers(0, 64, len(row))
    check_grads(mx.array(row), mx.array(col), *features(64, 64, 4, 32, seed=23))


def test_gradients_skip(device):
    row, col = random_graph(30, 30, 300, seed=24)
    skip = mx.array(np.random.default_rng(24).random(300) < 0.3)
    check_grads(row, col, *features(30, 30, 2, 32, seed=24), skip=skip)


def test_gradients_large_scores(device):
    row, col = random_graph(30, 30, 300, seed=25)
    x_dst, x_src, att = features(30, 30, 2, 32, seed=25, scale=8.0)
    check_grads(row, col, x_dst, x_src, att, atol=5e-3, rtol=5e-3)


def test_gradients_more_than_128_channels(device):
    row, col = random_graph(20, 20, 150, seed=26)
    check_grads(row, col, *features(20, 20, 1, 160, seed=26))


def test_gradients_no_edges(device):
    row = mx.array(np.zeros(0, np.int64))
    col = mx.array(np.zeros(0, np.int64))
    x_dst, x_src, att = features(5, 5, 2, 8)
    csr = coo_to_csr(row, col, 5, num_cols=5)
    grads = mx.grad(
        lambda a, b, c: gatv2_attention(a, b, c, csr=csr).sum(), argnums=(0, 1, 2)
    )(x_dst, x_src, att)
    assert all(np.all(np.array(g) == 0) for g in grads)


def test_gradients_deterministic(device):
    row, col = random_graph(100, 100, 2000, seed=27)
    x_dst, x_src, att = features(100, 100, 4, 32, seed=27)
    csr = coo_to_csr(row, col, 100, num_cols=100)
    f = mx.grad(
        lambda a, b, c: gatv2_attention(a, b, c, csr=csr).square().sum(),
        argnums=(0, 1, 2),
    )
    first, second = f(x_dst, x_src, att), f(x_dst, x_src, att)
    assert all(np.array_equal(np.array(a), np.array(b)) for a, b in zip(first, second))


def test_gradient_needs_the_transpose():
    row, col = random_graph(10, 10, 40)
    x_dst, x_src, att = features(10, 10, 1, 8)
    csr = coo_to_csr(row, col, 10, num_cols=10, transpose=False)
    gatv2_attention(x_dst, x_src, att, csr=csr)  # the forward pass works
    with pytest.raises(Exception, match="transpose"):
        mx.grad(lambda xs: gatv2_attention(x_dst, xs, att, csr=csr).sum())(x_src)


def test_bad_shapes():
    row, col = random_graph(10, 10, 40)
    x_dst, x_src, att = features(10, 10, 2, 8)
    csr = coo_to_csr(row, col, 10, num_cols=10)
    with pytest.raises(ValueError):
        gatv2_attention(x_dst, x_src[:, :1], att, csr=csr)  # heads differ
    with pytest.raises(ValueError):
        gatv2_attention(x_dst, x_src, att[:, :4], csr=csr)  # att channels
    with pytest.raises(ValueError):
        gatv2_attention(x_dst, x_src, att, csr=csr, skip=mx.zeros((3,), mx.bool_))
    with pytest.raises(ValueError):
        gatv2_attention(x_dst[:5], x_src, att, csr=csr)  # rowptr != num_dst + 1
