"""The IMEX level sweep (:class:`MCEq.solvers.imex.LevelSweep`, :ref:`preconditioner <imex-sweep>`)
on the host: the ``imex_sweep_f64`` kernel of :mod:`MCEq.solvers._kernels.etd2`,
threaded over the states of a level on ``config.threads`` workers."""

from ctypes import POINTER, c_double, c_float, c_int, c_longlong

import numpy as np

from MCEq import config

contig = np.ascontiguousarray


def _p(a, ctype):
    """ctypes pointer of the array ``a`` as ``ctype``."""
    return a.ctypes.data_as(POINTER(ctype))


def _csr_arrays(ptr, cols, *vals):
    """A group of the sweep as int64 row pointers, int32 columns and fp32 values."""
    return (
        contig(ptr, dtype=np.int64),
        contig(cols, dtype=np.int32),
        *(contig(v, dtype=np.float32) for v in vals),
    )


class HostLevelKernel:
    """The sweep of a numpy :class:`MCEq.solvers.imex.LevelSweep`: entry values
    in fp32 (the sweep is the preconditioner and bound by their memory
    traffic), sums, states and the corner algebra in fp64."""

    #: Precision of the corner inverses ``kinv`` that ``LevelSweep.prepare`` passes.
    dtype = np.dtype(np.float64)

    def __init__(self, sweep):
        from MCEq.solvers._kernels import etd2

        self._fn = etd2.imex_sweep_f64
        op = sweep.op
        self.n_k = op.n_k
        self.n_D = 0 if op.mix is None else op.mix.shape[0]
        self.n_P = 0 if op.T_P is None else op.T_P.shape[0]
        placeholder = np.zeros(1)  # stands for an absent mix or T_P
        # the arrays behind the pointers, kept alive with them
        self._p_group = _csr_arrays(*sweep._group_p)  # m_ptr, m_col, va, vd
        self._q_group = _csr_arrays(*sweep._group_q)  # b_ptr, b_col, vb
        bounds = [a for a, _ in sweep.levels] + [sweep.levels[-1][1]]
        self._bounds = contig(bounds, dtype=np.int32)
        self._mix = placeholder if op.mix is None else contig(op.mix, dtype=np.float64)
        self._tp = placeholder if op.T_P is None else contig(op.T_P, dtype=np.float64)
        self._slot = np.full(op.N, -1, dtype=np.int32)  # corner slot, -1 outside
        if sweep.corner is not None:
            self._slot[sweep.corner] = np.arange(len(sweep.corner))
        m_ptr, m_col, va, vd = self._p_group
        b_ptr, b_col, vb = self._q_group
        self._args = (
            _p(m_ptr, c_longlong),
            _p(m_col, c_int),
            _p(va, c_float),
            _p(vd, c_float),
            _p(b_ptr, c_longlong),
            _p(b_col, c_int),
            _p(vb, c_float),
            _p(self._mix, c_double),
            _p(self._tp, c_double),
        )
        self._step = None

    def set_step(self, prepared):
        """Keep the ``prepare`` tuple ``(c, ri, den, w, kinv)`` of a step."""
        c, ri, den, w, kinv = prepared
        arrays = [contig(a, dtype=np.float64) for a in (den, w)]
        arrays.append(np.zeros(1) if kinv is None else contig(kinv))
        self._step = (float(c), float(ri), arrays)

    def __call__(self, b):
        """Solve for ``b`` ``(N, n_k, K)`` in level order with the step set by :meth:`set_step`."""
        c, ri, (den, w, kinv) = self._step
        b = contig(b, dtype=np.float64)
        x, xs = np.empty_like(b), np.empty_like(b)
        status = self._fn(
            len(self._bounds) - 1,
            _p(self._bounds, c_int),
            self.n_k,
            b.shape[2],
            self.n_D,
            self.n_P,
            *self._args,
            _p(kinv, c_double),
            _p(self._slot, c_int),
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
