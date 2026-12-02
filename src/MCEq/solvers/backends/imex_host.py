"""The IMEX level sweep (:class:`MCEq.solvers.imex.LevelSweep`) on the host:
the ``imex_sweep_f64`` kernel of :mod:`MCEq.solvers._kernels.etd2`, threaded
over the states of a level on ``config.threads`` workers."""

from ctypes import POINTER, c_double, c_float, c_int, c_longlong

import numpy as np

from MCEq import config


def _p(a, ctype):
    return a.ctypes.data_as(POINTER(ctype))


class HostLevelKernel:
    """The sweep of a numpy :class:`MCEq.solvers.imex.LevelSweep`: entry values
    in fp32 (the sweep is the preconditioner and bound by their memory
    traffic), sums, states and the corner algebra in fp64."""

    dtype = np.dtype(np.float64)

    def __init__(self, sweep):
        from MCEq.solvers._kernels import etd2

        self._fn = etd2.imex_sweep_f64
        op = sweep.op
        f64 = np.ascontiguousarray

        def csr(ptr, cols, *vals):
            return (
                f64(ptr, dtype=np.int64),
                f64(cols, dtype=np.int32),
                *(f64(v, dtype=np.float32) for v in vals),
            )

        m_ptr, m_col, va, vd = csr(*sweep._mixed)
        b_ptr, b_col, vb = csr(*sweep._band)
        bounds = [a for a, _ in sweep.levels] + [sweep.levels[-1][1]]
        self.n_k = op.n_k
        self.n_D = 0 if op.mix is None else op.mix.shape[0]
        self.n_P = 0 if op.T_P is None else op.T_P.shape[0]
        dummy = np.zeros(1)
        slot = np.full(op.N, -1, dtype=np.int32)
        if sweep.corner is not None:
            slot[sweep.corner] = np.arange(len(sweep.corner))
        # kept alive with the pointers
        self._arrays = (
            f64(bounds, dtype=np.int32),
            m_ptr,
            m_col,
            va,
            vd,
            b_ptr,
            b_col,
            vb,
            dummy if op.mix is None else f64(op.mix, dtype=np.float64),
            dummy if op.T_P is None else f64(op.T_P, dtype=np.float64),
            slot,
        )
        lev, m_ptr, m_col, va, vd, b_ptr, b_col, vb, mix, tp, slot = self._arrays
        self._head = (len(bounds) - 1, _p(lev, c_int))
        self._mats = (
            _p(m_ptr, c_longlong),
            _p(m_col, c_int),
            _p(va, c_float),
            _p(vd, c_float),
            _p(b_ptr, c_longlong),
            _p(b_col, c_int),
            _p(vb, c_float),
            _p(mix, c_double),
            _p(tp, c_double),
        )
        self._slot = _p(slot, c_int)
        self._step = None

    def set_step(self, prepared):
        """Keep the ``prepare`` tuple ``(c, ri, den, w, kinv)`` of a step."""
        c, ri, den, w, kinv = prepared
        arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in (den, w)]
        arrays.append(np.zeros(1) if kinv is None else np.ascontiguousarray(kinv))
        self._step = (float(c), float(ri), arrays)

    def __call__(self, b):
        """Solve for ``b`` ``(N, n_k, K)`` in level order with the step set by :meth:`set_step`."""
        c, ri, (den, w, kinv) = self._step
        b = np.ascontiguousarray(b, dtype=np.float64)
        x, xs = np.empty_like(b), np.empty_like(b)
        n_lev, lev = self._head
        status = self._fn(
            n_lev,
            lev,
            self.n_k,
            b.shape[2],
            self.n_D,
            self.n_P,
            *self._mats,
            _p(kinv, c_double),
            self._slot,
            _p(den, c_double),
            _p(w, c_double),
            c,
            ri,
            _p(b, c_double),
            _p(x, c_double),
            _p(xs, c_double),
            max(1, int(config.threads)),
        )
        if status:
            raise MemoryError("imex_sweep_f64: scratch allocation failed")
        return x
