"""Apple Accelerate bindings of the ETD2 off-diagonal SpMM.

:class:`CsrApplyOff` (the default of :func:`accelerate_backend`) runs both
products in one multithreaded CSR kernel of the ``spacc`` extension;
:class:`SpaccApplyOff` drives Accelerate's Sparse BLAS handles
(:class:`MCEq.solvers._kernels.spacc.SpaccMatrix`). The extension is
imported only when needed because it exists on macOS only.
"""

from ctypes import POINTER, c_double, c_int, c_longlong

import numpy as np
import scipy.sparse as sp

from MCEq import config
from MCEq.solvers import numerics
from MCEq.solvers.backends.host import (
    _C_SCALAR,
    CtypesApplyOff,
    HostBackend,
    state_dtype,
)

#: Nonzeros per row block of :class:`CsrApplyOff`; a block's rows stay in
#: cache while the column chunks pass over them.
_BLOCK_NNZ = 16384


class SpaccApplyOff(CtypesApplyOff):
    """The apply-off binding on Accelerate: row-major SpMM with
    ``ldb = ldc = K`` (SpMV at K = 1). Accelerate accumulates without beta,
    so an overwritten output is zeroed first."""

    name = "accelerate"

    def _spmm(self, m, alpha, x, out, overwrite):
        if overwrite:
            out.fill(0.0)
        x_p, out_p = self._ptr(x), self._ptr(out)
        if self.K == 1:
            m.gemv_ctargs(alpha, x_p, out_p)
        else:
            m.gemm_ctargs(alpha, self.K, x_p, self.K, out_p, self.K, layout=101)


class CsrApplyOff:
    """``out = int_off x + ri dec_off x`` in one pass of the ``csr_apply_off``
    kernel over the C-contiguous ``(dim, K)`` buffers of the driver; with
    ``accumulate`` the result is added to ``out``.

    Args:
      int_off, dec_off: scipy sparse matrices; cast to ``dtype`` once.
      dtype: float64 or float32.
      threads: worker count, default ``config.mkl_threads``; 1 runs serially.
    """

    name = "accelerate"

    def __init__(self, int_off, dec_off, dtype=np.float64, threads=None):
        from MCEq.solvers._kernels.spacc import spacc

        self.dtype = np.dtype(dtype)
        self._ct = POINTER(_C_SCALAR[self.dtype])
        self._fn = getattr(
            spacc, "csr_apply_off_" + ("f64" if self.dtype == np.float64 else "f32")
        )
        self.threads = max(1, int(config.mkl_threads if threads is None else threads))
        self._csr = []
        for m in (int_off, dec_off):
            m = sp.csr_matrix(m, dtype=self.dtype)
            m.sum_duplicates()
            self._csr.append(
                (
                    np.ascontiguousarray(m.indptr, dtype=np.int64),
                    np.ascontiguousarray(m.indices, dtype=np.int32),
                    np.ascontiguousarray(m.data, dtype=self.dtype),
                )
            )
        dim = int_off.shape[0]
        # row blocks of about _BLOCK_NNZ nonzeros, at least 16 per worker
        work = np.zeros(dim + 1, dtype=np.int64)
        for ptr, _, _ in self._csr:
            work += ptr
        work += np.arange(dim + 1)
        nblk = int(min(dim, max(16 * self.threads, work[-1] // _BLOCK_NNZ, 1)))
        blk = np.searchsorted(work, np.linspace(0, work[-1], nblk + 1))
        blk[0], blk[-1] = 0, dim
        self._blk = np.unique(blk).astype(np.intc)
        self._args = [len(self._blk) - 1, self._blk.ctypes.data_as(POINTER(c_int))]
        for ptr, ind, val in self._csr:
            self._args += [
                ptr.ctypes.data_as(POINTER(c_longlong)),
                ind.ctypes.data_as(POINTER(c_int)),
                val.ctypes.data_as(self._ct),
            ]
        self._ri = None
        self._ptrs = {}

    def bind(self, dim, K, nsteps):
        self.K = K
        self._ptrs = {}
        self._ri = np.zeros(K, dtype=self.dtype)
        self._ri_p = self._ri.ctypes.data_as(self._ct)

    def _ptr(self, arr):
        """ctypes pointer of a driver buffer, memoized with the array."""
        entry = self._ptrs.get(id(arr))
        if entry is None or entry[0] is not arr:
            if not arr.flags.c_contiguous:
                raise ValueError("CsrApplyOff: buffers must be C-contiguous")
            entry = self._ptrs[id(arr)] = (arr, arr.ctypes.data_as(self._ct))
        return entry[1]

    def __call__(self, x, out, ri, accumulate=False):
        if np.ndim(ri) == 0:
            self._ri[0] = ri
            step = 0
        else:
            np.copyto(self._ri, ri)
            step = 1
        a = self._args
        self._fn(
            a[0], a[1], self.K, a[2], a[3], a[4], a[5], a[6], a[7],
            self._ri_p, step, int(accumulate), self._ptr(x), self._ptr(out),
            self.threads,
        )  # fmt: skip

    def close(self):
        self._ptrs = {}


class AccelerateBackend(HostBackend):
    """:class:`HostBackend` with the loss band of a Legendre operator on the
    CSR kernel and the diagonal factors in the threaded C stage
    ``etd2_diag_factors`` of the extension."""

    def _diagonal_factors(self, h, ri, bufs):
        from MCEq.solvers._kernels.spacc import spacc

        d_int, d_dec = self.d_int, self.d_dec
        eD = bufs["eD"]
        K = eD.shape[1] if eD.ndim == 2 else 1
        lane = np.empty((2, K))
        lane[0], lane[1] = h, ri
        p = POINTER(c_double)
        arrays = [lane[0], lane[1], d_int, d_dec, eD, bufs["phi1"], bufs["phi2"]]
        if not all(a.flags.c_contiguous and a.dtype == np.float64 for a in arrays):
            super()._diagonal_factors(h, ri, bufs)
            return
        spacc.etd2_diag_factors(
            eD.shape[0], K, int(d_int.ndim == 2), numerics._PHI1_SMALL,
            numerics._PHI2_SMALL, *(a.ctypes.data_as(p) for a in arrays),
            self._apply_off.threads,
        )  # fmt: skip

    def bind(self, dim, K, per_lane, nsteps):
        super().bind(dim, K, per_lane, nsteps)
        if self.op.band_off is not None:
            if self._band is None:
                empty = sp.csr_matrix(self.op.band_off.shape)
                self._band = CsrApplyOff(self.op.band_off, empty, self.dtype)
            self._band.bind(dim, K, nsteps)

    def apply_band(self, x, out):
        """``out += band_off x``."""
        self._band(x, out, 0.0, accumulate=True)

    def close(self):
        if self._band is not None:
            self._band.close()
        super().close()


def accelerate_backend(op, dtype=np.float64):
    """Host backend on the multithreaded CSR kernel of the Accelerate
    extension (:class:`CsrApplyOff`)."""
    dtype = state_dtype(dtype)
    return AccelerateBackend(op, CsrApplyOff(op.int_off, op.dec_off, dtype), dtype)
