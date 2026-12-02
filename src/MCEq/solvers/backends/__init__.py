"""Backends of the ETD2RK step loop: the compiled CPU kernels, MKL and CUDA.

No module here loads a shared library, imports cupy or probes hardware at
import time.
"""

import numpy as np
import scipy.sparse as sp

from MCEq.config import detect
from MCEq.solvers.backends.cuda import CudaBackend, CudaSpmm
from MCEq.solvers.backends.host import CsrApplyOff, cpu_backend
from MCEq.solvers.backends.mkl import mkl_backend

__all__ = [
    "CudaBackend",
    "DerivativeProducts",
    "cpu_backend",
    "make_backend",
    "make_spmm",
    "mkl_backend",
]


def make_backend(op, kernel, dtype=np.float64, device_id=0, operator_dtype=None):
    """Backend of the compiled operator ``op`` for ``kernel``, a name of
    :data:`MCEq.config.detect.KERNELS` or its alias; ``device_id`` and
    ``operator_dtype`` apply to CUDA only."""
    name = detect.ALIASES.get(kernel.lower(), kernel.lower())
    if name == "cpu_etd2":
        return cpu_backend(op, dtype)
    if name == "mkl_etd2":
        return mkl_backend(op, dtype)
    if name == "cuda_etd2":
        return CudaBackend(op, device_id, dtype, operator_dtype)
    raise ValueError(
        f"Unsupported kernel {kernel!r}; choose one of {', '.join(detect.KERNELS)}."
    )


def make_spmm(xp, a, b=None, n_k=1, dtype=np.float64):
    """``a x + ri b x`` (``b`` None: ``a x``) with the SpMM of the array
    module ``xp``: :class:`~MCEq.solvers.backends.host.CsrApplyOff` on the
    host, :class:`~MCEq.solvers.backends.cuda.CudaSpmm` on CuPy, both on one
    pattern for ``n_k`` mode blocks."""
    b = sp.csr_matrix(a.shape) if b is None else b
    if xp is np:
        return CsrApplyOff(a, b, dtype, n_k)
    return CudaSpmm(xp, a, b, dtype, n_k=n_k)


class DerivativeProducts:
    """The derivative matrices ``G_k`` of tangent columns on a backend: the
    off-diagonal products ``off(k, x) = G_k^off x`` (:func:`make_spmm`) and
    the diagonals ``diagonal`` ``(dim, n)``.

    Args:
      mats: sparse ``G_k`` in the state's own order.
      xp: array module (numpy or cupy, on the current device).
      n_k: mode blocks of the state.
      perm: layout permutation of the operator, or None.
      dtype: precision of the products.
    """

    def __init__(self, mats, xp, n_k=1, perm=None, dtype=np.float64):
        diags, self._offs = [], []
        for m in mats:
            m = sp.csr_matrix(m)
            d = m.diagonal()
            off = (m - sp.diags(d)).tocsr()
            off.eliminate_zeros()
            if perm is not None:
                d, off = d[perm], off[perm][:, perm].tocsr()
            diags.append(d)
            self._offs.append(make_spmm(xp, off, n_k=n_k, dtype=dtype))
        self.n = len(mats)
        self.diagonal = xp.asarray(np.stack(diags, axis=1).astype(dtype))

    def off(self, k, x):
        """``G_k^off x`` for ``x`` ``(dim, c)``, a new array."""
        return self._offs[k].product(x)
