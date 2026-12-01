"""Real Accelerate SpMM: precision, dense order, and leading dimensions."""

import ctypes

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from MCEq import config


@pytest.mark.skipif(not config.has_accelerate, reason="Accelerate only on macOS")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("layout", [101, 102], ids=["rowmajor", "colmajor"])
@pytest.mark.parametrize("K", [3, 70])
def test_spacc_gemm_layout_and_strides(dtype, layout, K):
    """Rectangular operands with padding expose swapped dimensions or strides.

    Nonzero C pins accumulating semantics; untouched padding detects writes
    outside the output. Both precisions cross the old 64-column tile boundary.
    """
    from MCEq.solvers._kernels.spacc import SpaccMatrix

    rng = np.random.default_rng(42)
    A = csr_matrix(rng.uniform(-1, 1, (5, 9)).astype(dtype))
    B = rng.uniform(-1, 1, (9, K)).astype(dtype)
    C = rng.uniform(-1, 1, (5, K)).astype(dtype)
    alpha = 0.7
    if layout == 101:
        b_store = np.full((9, K + 3), 123, dtype=dtype)
        c_store = np.full((5, K + 3), 123, dtype=dtype)
        b_view, c_view = b_store[:, :K], c_store[:, :K]
        ldb = ldc = K + 3
        padding = c_store[:, K:]
    else:
        b_store = np.full((12, K), 123, dtype=dtype, order="F")
        c_store = np.full((8, K), 123, dtype=dtype, order="F")
        b_view, c_view = b_store[:9], c_store[:5]
        ldb, ldc = 12, 8
        padding = c_store[5:]
    b_view[:] = B
    c_view[:] = C
    ptr = ctypes.POINTER(ctypes.c_double if dtype is np.float64 else ctypes.c_float)
    handle = SpaccMatrix(A, dtype=dtype)
    try:
        handle.gemm_ctargs(
            alpha,
            K,
            b_view.ctypes.data_as(ptr),
            ldb,
            c_view.ctypes.data_as(ptr),
            ldc,
            layout=layout,
        )
    finally:
        handle.close()
    tol = 1e-12 if dtype is np.float64 else 1e-5
    np.testing.assert_allclose(c_view, C + alpha * (A @ B), rtol=tol, atol=tol)
    np.testing.assert_array_equal(padding, 123)
    np.testing.assert_array_equal(b_view, B)


@pytest.mark.skipif(not config.has_accelerate, reason="Accelerate only on macOS")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_spacc_construction_releases_input_arrays(dtype):
    """Committed handles own their values and keep no CSR/COO construction copy."""
    import gc
    import weakref

    from MCEq.solvers._kernels.spacc import SpaccMatrix

    matrix = csr_matrix([[1, 0, 3], [0, 2, 0], [4, 0, 5]], dtype=dtype)
    refs = [weakref.ref(a) for a in (matrix.data, matrix.indices, matrix.indptr)]
    handle = SpaccMatrix(matrix, dtype=dtype)
    matrix.data.fill(0)
    del matrix
    gc.collect()
    assert all(ref() is None for ref in refs)
    out = np.zeros(3, dtype=dtype)
    try:
        handle.gemv_npargs(1.0, np.ones(3, dtype=dtype), out)
    finally:
        handle.close()
    np.testing.assert_array_equal(out, [4, 2, 9])


@pytest.mark.skipif(not config.has_accelerate, reason="Accelerate only on macOS")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("K", [1, 3, 8, 15, 70])
@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("per_lane", [False, True])
def test_csr_apply_off_matches_scipy(dtype, K, threads, per_lane):
    """``int_off x + ri dec_off x`` against scipy: column chunks of 8, 4, 2, 1,
    serial and threaded row blocks, a scalar ``ri`` or one per lane, then
    accumulated onto the first result."""
    import scipy.sparse as sp

    from MCEq.solvers.backends.accelerate import CsrApplyOff

    rng = np.random.default_rng(7)
    dim = 300
    A = sp.random(dim, dim, density=0.05, random_state=1, format="csr")
    B = sp.random(dim, dim, density=0.02, random_state=2, format="lil")
    B[5] = 0.0  # an empty row
    B = B.tocsr()
    x = rng.uniform(-1, 1, (dim, K)).astype(dtype)
    ri = rng.uniform(0.5, 2, K) if per_lane else 0.7
    out = np.full((dim, K), np.nan, dtype=dtype)
    f = CsrApplyOff(A, B, dtype=dtype, threads=threads)
    f.bind(dim, K, 1)
    f(x, out, np.asarray(ri, dtype=dtype) if per_lane else ri)
    x64 = x.astype(np.float64)
    ref = A @ x64 + (B @ x64) * ri
    f(x, out, np.asarray(ri, dtype=dtype) if per_lane else ri, accumulate=True)
    ref = 2 * ref
    rtol = 1e-12 if dtype is np.float64 else 1e-5
    np.testing.assert_allclose(out, ref, rtol=rtol, atol=rtol * np.abs(ref).max())


@pytest.mark.skipif(not config.has_accelerate, reason="Accelerate only on macOS")
@pytest.mark.parametrize("shape", ["shared", "lanes", "lane_diagonals"])
def test_c_diag_factors_match_numpy(shape):
    """``etd2_diag_factors`` against :func:`MCEq.solvers.numerics.diagonal_factors`
    across both Taylor branches, with a lane at ``h == 0``."""
    from types import SimpleNamespace

    from MCEq.solvers import numerics
    from MCEq.solvers.backends.accelerate import AccelerateBackend

    rng = np.random.default_rng(3)
    dim, K = 5000, 7
    mag = 10.0 ** rng.uniform(-8, 1, dim)
    d_int, d_dec = -mag, -rng.uniform(0, 1, dim) * mag
    if shape == "shared":
        h, ri, bshape = 0.37, 1.3, (dim,)
    else:
        h, ri, bshape = rng.uniform(0, 5, K), rng.uniform(0.1, 3, K), (dim, K)
        h[2] = 0.0
        if shape == "lane_diagonals":
            s = rng.uniform(0.5, 2, (dim, K))
            d_int, d_dec = d_int[:, None] * s, d_dec[:, None] * s
    ref = numerics.step_buffers(bshape)
    numerics.diagonal_factors(h, ri, d_int, d_dec, ref)
    be = AccelerateBackend.__new__(AccelerateBackend)
    be.d_int, be.d_dec = d_int, d_dec
    be._apply_off = SimpleNamespace(threads=4)
    got = numerics.step_buffers(bshape)
    be._diagonal_factors(h, ri, got)
    for name in ("eD", "phi1", "phi2"):
        np.testing.assert_allclose(got[name], ref[name], rtol=4e-16, atol=0)
