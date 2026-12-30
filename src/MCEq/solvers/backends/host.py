"""The host backend: compiled C step stages and BLAS GEMMs.

:class:`HostBackend` executes every stage of
:func:`MCEq.solvers.etd2.etd2_driver` on host arrays. The off-diagonal SpMM
is the CSR kernel of :mod:`MCEq.solvers._kernels.etd2` (:class:`CsrApplyOff`)
or Intel MKL (:mod:`MCEq.solvers.backends.mkl`, on :class:`CtypesApplyOff`).
The loss band of Legendre operators, the diagonal factors, the predictor and
the corrector run in the compiled kernels on ``config.threads`` workers; the
Legendre mode mixing is a dense BLAS GEMM.

Precision rule of every backend: the diagonals and the phi factors are
evaluated in fp64 and cast once to the state dtype; the state, the scratch
buffers and the off-diagonal operator are stored in the state dtype. At fp32
the driver solves for ``s * phi`` with ``s`` a power of two
(:func:`MCEq.solvers.etd2._fp32_scale`).
"""

from contextlib import nullcontext
from ctypes import POINTER, c_double, c_float, c_int, c_longlong

import numpy as np
import scipy.sparse as sp

from MCEq import config
from MCEq.operators.compiled import PATTERN_SLACK, coupled_corner, mode_pattern
from MCEq.solvers import numerics
from MCEq.solvers.numerics import diagonal_factors, step_buffers

__all__ = [
    "CsrApplyOff",
    "CtypesApplyOff",
    "HostBackend",
    "cpu_backend",
    "left_matmul",
    "parallel_slices",
    "serial_dense_blas",
    "state_dtype",
]

#: ctypes pointer type per state dtype.
_C_POINTER = {np.float64: POINTER(c_double), np.float32: POINTER(c_float)}

#: ctypes scalar per state dtype, for the sparse-library pointer arguments.
_C_SCALAR = {np.dtype(np.float64): c_double, np.dtype(np.float32): c_float}


def serial_dense_blas(xp):
    """Limit OpenBLAS/BLIS to one thread while host kernels (``xp`` numpy)
    use the thread budget; a null context otherwise.

    Idle BLAS workers spin and take the cores of the kernel workers, and the
    small dense products numpy sends to OpenBLAS stall.
    """
    if xp is not np:
        return nullcontext()
    from threadpoolctl import ThreadpoolController

    blas = ThreadpoolController().select(internal_api=["openblas", "blis"])
    return blas.limit(limits=1)


_POOL = None


def parallel_slices(fn, n, grain=1):
    """``fn(lo, hi)`` over ``config.threads`` slices of ``range(n)`` (at least
    ``grain`` each) on a persistent thread pool, for numpy calls that release
    the GIL; idle pool threads block instead of spinning."""
    global _POOL
    t = max(1, min(int(config.threads), n // grain))
    if t == 1:
        fn(0, n)
        return
    if _POOL is None or _POOL._max_workers < t:
        from concurrent.futures import ThreadPoolExecutor

        _POOL = ThreadPoolExecutor(t)
    edges = np.linspace(0, n, t + 1).astype(int)
    list(_POOL.map(lambda i: fn(edges[i], edges[i + 1]), range(t)))


def left_matmul(matrix, plane, out=None):
    """:func:`MCEq.solvers.numerics.left_matmul` on column slices of the
    thread pool: the dense mode algebra runs under the one-thread BLAS limit
    of :func:`serial_dense_blas`. ``out`` may be ``plane`` (in place)."""
    plane_2d = plane.reshape(plane.shape[0], -1)
    shape = (matrix.shape[0], plane_2d.shape[1])
    if out is None:
        res = np.empty(shape, dtype=np.result_type(matrix, plane_2d))
    else:
        res = out.reshape(shape)
    in_place = np.may_share_memory(res, plane_2d)

    def part(a, b):
        if in_place:  # a slice's columns depend only on themselves
            res[:, a:b] = matrix @ plane_2d[:, a:b]
        else:
            np.matmul(matrix, plane_2d[:, a:b], out=res[:, a:b])

    parallel_slices(part, shape[1], 1 << 12)
    return res.reshape((matrix.shape[0],) + plane.shape[1:]) if out is None else out


def state_dtype(dtype):
    """``dtype`` as float64 or float32; anything else raises ``ValueError``."""
    dtype = np.dtype(dtype)
    if dtype not in (np.float64, np.float32):
        raise ValueError(f"state dtype must be float32 or float64, got {dtype}")
    return dtype


def _kernels():
    """The compiled stage module, imported on first use."""
    from MCEq.solvers._kernels import etd2

    return etd2


#: Nonzeros per row block of :class:`CsrApplyOff`.
_BLOCK_NNZ = 65536


class CsrApplyOff:
    """``F = int_off x + ri dec_off x``, the off-diagonal product of the ETD2
    step (:ref:`solver-math`, stages 2 and 4), in one pass of the
    ``csr_apply_off`` kernel over the C-contiguous ``(dim, K)`` buffers of the
    driver, on ``config.threads`` workers; with ``accumulate`` the result is
    added to ``out``. The operators are cast to ``dtype`` once; on ``n_k``
    angular modes of (nearly) one pattern the pattern is stored once
    (:func:`~MCEq.operators.compiled.mode_pattern`)."""

    name = "cpu"

    def __init__(self, int_off, dec_off, dtype=np.float64, n_k=1):
        self.dtype = np.dtype(dtype)
        self._ct = _C_POINTER[self.dtype.type]
        suffix = "f64" if self.dtype == np.float64 else "f32"
        self._fn = getattr(_kernels(), "csr_apply_off_" + suffix)
        patterns = [mode_pattern([m], n_k, PATTERN_SLACK) for m in (int_off, dec_off)]
        if None in patterns:
            n_k = 1
            patterns = [mode_pattern([m], 1) for m in (int_off, dec_off)]
        self.n_k, self.n_state = n_k, int_off.shape[0] // n_k
        # (indptr, indices, values) of A and B; keeps the arrays behind the
        # pointers in _mats alive
        self._csr = [
            (ptr, ind, np.ascontiguousarray(val, dtype=self.dtype))
            for ptr, ind, (val,) in patterns
        ]
        # The kernel schedules each row block for every group of modes.
        # Size blocks by one mode's work so more modes don't also shrink them.
        n = self.n_state
        work = self._csr[0][0] + self._csr[1][0] + np.arange(n + 1)
        # Keep enough blocks for load balancing, especially for 1D batches.
        min_blocks = max(1, int(config.threads), 128 // n_k)
        nblk = int(min(n, max(min_blocks, work[-1] // _BLOCK_NNZ)))
        blk = np.searchsorted(work, np.linspace(0, work[-1], nblk + 1))
        blk[0], blk[-1] = 0, n
        self._blk = np.unique(blk).astype(np.intc)
        self._mats = [self._blk.size - 1, self._blk.ctypes.data_as(POINTER(c_int))]
        for ptr, ind, val in self._csr:
            self._mats += [
                ptr.ctypes.data_as(POINTER(c_longlong)),
                ind.ctypes.data_as(POINTER(c_int)),
                val.ctypes.data_as(self._ct),
                val.shape[1],
            ]
        self.K = None
        self._ptrs = {}

    def bind(self, dim, K, nsteps=0):
        """Prepare for ``(dim, K)`` buffers."""
        self.K = K
        self._threads = max(1, int(config.threads))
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
        """``out = acc out + int_off x + ri dec_off x`` on driver buffers;
        ``ri`` a scalar or ``(K,)``."""
        self._run(self._ptr(x), self._ptr(out), ri, accumulate)

    def product(self, x, ri=0.0, out=None):
        """``int_off x + ri dec_off x`` of a ``(dim, K)`` array ``x`` (scalar
        ``ri``) as a new array, or added to the C-contiguous ``out``; the
        pointers are not memoized."""
        x = np.ascontiguousarray(x, dtype=self.dtype)
        if self.K != x.shape[1]:
            self.bind(*x.shape)
        acc = out is not None
        if not acc:
            out = np.empty_like(x)
        elif not out.flags.c_contiguous or out.dtype != self.dtype:
            raise ValueError("CsrApplyOff.product: out must be C-contiguous")
        self._run(x.ctypes.data_as(self._ct), out.ctypes.data_as(self._ct), ri, acc)
        return out

    def _run(self, x_p, out_p, ri, accumulate):
        """Launch the kernel on the pointers ``x_p``, ``out_p``."""
        per_lane = np.ndim(ri) > 0
        if per_lane:
            np.copyto(self._ri, ri)
        else:
            self._ri[0] = ri
        nblk, blk, *mats = self._mats
        self._fn(
            nblk,
            blk,
            self.K,
            self.n_k,
            self.n_state,
            *mats,
            self._ri_p,
            int(per_lane),
            int(accumulate),
            x_p,
            out_p,
            self._threads,
        )

    def close(self):
        self._ptrs = {}


class CtypesApplyOff:
    """``out = int_off x + ri dec_off x`` through the sparse handles of a
    ctypes library, on the C-contiguous ``(dim, K)`` buffers of the driver.

    A scalar ``ri`` rides the alpha of the decay product; a ``(K,)`` lane row
    scales a separate accumulator. ``owns`` closes the handles with the
    binding. Subclasses issue one product in :meth:`_spmm`.
    """

    def __init__(self, int_handle, dec_handle, owns=False, dtype=np.float64):
        self.int_off, self.dec_off = (
            m if m is not None and m.nnz else None for m in (int_handle, dec_handle)
        )
        self.handles = [m for m in (self.int_off, self.dec_off) if m is not None]
        self.owns = owns
        self.dtype = np.dtype(dtype)

    def bind(self, dim, K, nsteps):
        self.K = K
        # Dropped first (the memo pins its arrays), so two generations of
        # staging never coexist.
        self._dec_buf = None
        self._ptrs = {}
        self._ptr_type = POINTER(_C_SCALAR[self.dtype])
        self._dec_buf = np.empty((dim, K), dtype=self.dtype)

    def _ptr(self, arr):
        p = self._ptrs.get(id(arr))
        if p is None:
            p = self._ptrs[id(arr)] = arr.ctypes.data_as(self._ptr_type)
        return p

    def _spmm(self, m, alpha, x, out, overwrite):
        """``out = alpha m x`` with ``overwrite``, else ``out += alpha m x``."""
        raise NotImplementedError

    def __call__(self, x, out, ri):
        if self.int_off is None:
            out.fill(0.0)
        else:
            self._spmm(self.int_off, 1.0, x, out, overwrite=True)
        if self.dec_off is not None:
            if np.ndim(ri) == 0:
                self._spmm(self.dec_off, float(ri), x, out, overwrite=False)
            else:
                self._spmm(self.dec_off, 1.0, x, self._dec_buf, overwrite=True)
                np.multiply(self._dec_buf, ri, out=self._dec_buf)
                np.add(out, self._dec_buf, out=out)

    def close(self):
        self._dec_buf = None
        self._ptrs = {}
        if self.owns:
            for m in self.handles:
                m.close()


class HostBackend:
    """Stage execution on host arrays for
    :func:`MCEq.solvers.etd2.etd2_driver`.

    ``op`` is the :class:`~MCEq.operators.compiled.CompiledOperator`,
    ``apply_off`` the SpMM binding of the sparse library and ``dtype`` the
    state precision (float64 or float32): the state, the scratch buffers and
    the operator are stored in it; the diagonals and the phi factors are
    computed in fp64 and cast once.
    """

    xp = np
    left_matmul = staticmethod(left_matmul)

    def __init__(self, op, apply_off, dtype=np.float64):
        self.op = op
        self.name = apply_off.name
        self.dtype = np.dtype(dtype).type
        self.d_int, self.d_dec = op.d_int, op.d_dec
        self._apply_off = apply_off
        self._band = None
        self._coupling = None
        self._ptr_cache = {}

    def bind(self, dim, K, per_lane, nsteps):
        if self.op.dim != dim:
            raise ValueError(
                f"HostBackend: operator dim {self.op.dim} != state dim {dim}"
            )
        fp64 = self.dtype is np.float64
        self._dim, self._K, self._per_lane = dim, K, per_lane
        shape = (dim, K) if per_lane else (dim,)
        # dropped first, so two generations of scratch never coexist
        self._bufs = self._corner = self._factors = None
        self._ptr_cache = {}
        self._bufs = step_buffers(shape)
        lay = self.op.layout
        if lay.coupled:
            # factor buffers and diagonals of the corner, flat over (mode, column)
            n_c = lay.n_P * lay.n_g
            self._corner = step_buffers((n_c, K) if per_lane else (n_c,))
            self._corner_diag = tuple(d.ravel() for d in self.op.exact_slot_diagonals)
        sfx = "f64" if fp64 else "f32"
        k = _kernels()
        self._predict = getattr(k, "etd2_predictor_" + sfx)
        self._correct = getattr(k, "etd2_corrector_" + sfx)
        self._ptr = _C_POINTER[self.dtype]
        # landing buffers for the cast of the fp64 factors (None at fp64)
        self._factors = (
            None if fp64 else tuple(np.empty(shape, dtype=self.dtype) for _ in range(3))
        )
        self._lane = np.empty((2, K if per_lane else 1))
        self._lane_rows = tuple(self._lane)
        self._threads = max(1, int(config.threads))
        self._apply_off.bind(dim, K, nsteps)
        if self.op.band_off is not None:
            if self._band is None:
                empty = sp.csr_matrix(self.op.band_off.shape)
                self._band = CsrApplyOff(
                    self.op.band_off, empty, self.dtype, self.op.n_modes
                )
            self._band.bind(dim, K, nsteps)

    def coupling(self):
        """``W, V, Vi`` of the compiled operator in the state dtype."""
        if self._coupling is None:
            c = self.op.coupling
            self._coupling = tuple(
                np.asarray(m, dtype=self.dtype) for m in (c.W, c.V, c.Vi)
            )
        return self._coupling

    def state_buffers(self, dim, K):
        return tuple(np.zeros((dim, K), dtype=self.dtype) for _ in range(4))

    def apply_off(self, x, out, ri):
        self._apply_off(x, out, ri)

    def apply_band(self, x, out):
        """``out += band_off x``: the continuous-loss off-diagonal of a
        Legendre operator."""
        self._band(x, out, 0.0, accumulate=True)

    def scale_diagonals(self, s):
        """Diagonals ``s d_int``, ``s d_dec`` of the column-scaled operator,
        ``s`` of shape ``(dim,)`` or ``(dim, K)`` (per lane); ``None``
        restores the operator's own."""
        if s is None:
            self.d_int, self.d_dec = self.op.d_int, self.op.d_dec
            return
        lanes = (slice(None), None) if np.ndim(s) == 2 else slice(None)
        self.d_int, self.d_dec = self.op.d_int[lanes] * s, self.op.d_dec[lanes] * s

    def _cast_factors(self, *factors):
        """Cast the fp64 factors to the state dtype; identity at fp64."""
        if self._factors is None:
            return factors
        for src, dst in zip(factors, self._factors):
            np.copyto(dst, src)
        return self._factors

    def diag_factors(self, h, ri):
        """``eD, h phi1, h phi2`` of ``h (d_int + ri d_dec)`` in the state
        dtype, ``(dim,)`` or ``(dim, K)``; on the sec(theta) corner the
        factors of ``h lam_j D0_i``. ``h`` and ``ri`` come in fp64 and the
        evaluation runs there."""
        b = self._bufs
        self._diagonal_factors(h, ri, b)
        if self._corner is not None:
            c = self._corner
            diagonal_factors(h, ri, *self._corner_diag, c)
            for name in ("eD", "phi1", "phi2"):
                dst = coupled_corner(self.op.layout, b[name])
                np.copyto(dst, c[name].reshape(dst.shape))
        return self._cast_factors(b["eD"], b["phi1"], b["phi2"])

    def _diagonal_factors(self, h, ri, b):
        """:func:`~MCEq.solvers.numerics.diagonal_factors` of the operator's
        diagonals into the buffers ``b``, in the C stage."""
        lane = self._lane  # lane rows (h, ri), (2, K)
        lane[0], lane[1] = h, ri
        h_p, ri_p, d_int, d_dec, eD, hphi1, hphi2 = self._ptrs(
            (*self._lane_rows, self.d_int, self.d_dec, b["eD"], b["phi1"], b["phi2"]),
            POINTER(c_double),
        )
        _kernels().etd2_diag_factors(
            b["eD"].shape[0],
            lane.shape[1],
            int(self.d_int.ndim == 2),
            numerics.PHI1_SMALL,
            numerics.PHI2_SMALL,
            h_p,
            ri_p,
            d_int,
            d_dec,
            eD,
            hphi1,
            hphi2,
            self._threads,
        )

    def _ptrs(self, arrays, ptr=None):
        """ctypes pointers of type ``ptr`` (default: the state dtype's) to
        ``arrays``, memoized by identity for the solve (``data_as`` costs more
        than a kernel at K = 1). Each entry keeps its array so a recycled
        ``id`` cannot hit."""
        cache = self._ptr_cache
        ptr = self._ptr if ptr is None else ptr
        out = []
        for arr in arrays:
            entry = cache.get((id(arr), ptr))
            if entry is None or entry[0] is not arr:
                entry = (arr, arr.ctypes.data_as(ptr))
                cache[(id(arr), ptr)] = entry
            out.append(entry[1])
        return out

    def predictor(self, eD, x, hphi1, F, out):
        """``a = eD x + hphi1 F`` (:ref:`solver-math`, stage 3)."""
        self._predict(
            self._dim,
            self._K,
            self._per_lane,
            *self._ptrs((eD, hphi1, x, F, out)),
        )

    def corrector(self, a, F_a, F, hphi2, out):
        """``x = a + hphi2 (F_a - F)`` (:ref:`solver-math`, stage 5)."""
        self._correct(
            self._dim,
            self._K,
            self._per_lane,
            *self._ptrs((hphi2, a, F_a, F, out)),
        )

    def asarray(self, a, dtype=None):
        return np.asarray(a, dtype=self.dtype if dtype is None else dtype)

    def to_host(self, a):
        return np.asarray(a, dtype=np.float64)

    def synchronize(self):
        pass

    def close(self):
        """Release the buffers, the coupling and the pointer memo (which pins
        the driver's state planes). Safe before a bind, idempotent after."""
        self._bufs = self._corner = self._factors = None
        self._coupling = None
        self._ptr_cache = {}
        self._apply_off.close()
        if self._band is not None:
            self._band.close()


def cpu_backend(op, dtype=np.float64):
    """Host backend on the CSR kernel of :mod:`MCEq.solvers._kernels.etd2`."""
    dtype = state_dtype(dtype)
    return HostBackend(
        op, CsrApplyOff(op.int_off, op.dec_off, dtype, op.n_modes), dtype
    )
