"""ctypes bindings of the compiled ETD2 stages, fp64 and fp32: predictor and
corrector (``etd2_kernels.c``), diagonal factors (``diag_factors.c``), the
off-diagonal CSR product (``csr_apply_off.c``) and the IMEX level sweep
(``imex_sweep.c``, fp64).

The formulas are those of :mod:`MCEq.solvers.numerics`, over the row-major
``(dim, K)`` state. The stage kernels take ``(dim, K, per_lane, *pointers)``: ``per_lane`` says
whether the factor arrays are ``(dim, K)``, one integration path per lane, or
``(dim,)``, one path shared by all of them.
"""

import os
import sysconfig
from ctypes import POINTER, c_double, c_float, c_int, c_longlong, cdll

_base = os.path.dirname(os.path.abspath(__file__))
_suffix = sysconfig.get_config_var("EXT_SUFFIX")
assert _suffix is not None, "Shared lib suffix was not identified."

# OpenMP workers sleep between calls instead of spinning, which would starve
# the BLAS threads of the dense stages. The runtime reads it when it loads, so
# it must be set before the library below; an explicit setting wins.
os.environ.setdefault("OMP_WAIT_POLICY", "passive")

_lib = None
for _fn in os.listdir(_base):
    if "libetd2_kernels" in _fn and _fn.endswith(_suffix):
        _lib = cdll.LoadLibrary(os.path.join(_base, _fn))
        break
if _lib is None:
    raise ImportError(
        "MCEq.solvers._kernels.etd2: failed to find compiled libetd2_kernels"
        f"{_suffix} in {_base}. The build step did not produce the "
        "shared library; re-run ``pip install -e .`` or check the "
        "etd2_kernels CMake target."
    )


def _bind(name, pointer):
    """Bind one kernel: ``(dim, K, per_lane)`` and five arrays of one dtype."""
    fn = getattr(_lib, name)
    fn.restype = None
    fn.argtypes = [c_int, c_int, c_int] + [pointer] * 5
    return fn


etd2_predictor_f64 = _bind("etd2_predictor_f64", POINTER(c_double))
etd2_corrector_f64 = _bind("etd2_corrector_f64", POINTER(c_double))
etd2_predictor_f32 = _bind("etd2_predictor_f32", POINTER(c_float))
etd2_corrector_f32 = _bind("etd2_corrector_f32", POINTER(c_float))

# out = acc out + A x + ri (B x) on row-major (dim, K) buffers; A, B block
# diagonal over n_k modes of n_state states, one CSR pattern (int64 row
# pointers) per matrix and the values of mode l at l * stride. Arguments:
# blocks, K, n_k, n_state, (ptr, idx, val, stride) of A and of B, ri,
# ri_step, acc, x, out, threads
for _sfx, _fl in (("f64", c_double), ("f32", c_float)):
    _kern = getattr(_lib, "csr_apply_off_" + _sfx)
    _kern.restype = c_int
    _kern.argtypes = [c_int, POINTER(c_int), c_int, c_int, c_int]
    _kern.argtypes += [
        POINTER(c_longlong),
        POINTER(c_int),
        POINTER(_fl),
        c_longlong,
    ] * 2
    _kern.argtypes += [POINTER(_fl), c_int, c_int, POINTER(_fl), POINTER(_fl), c_int]
csr_apply_off_f64, csr_apply_off_f32 = _lib.csr_apply_off_f64, _lib.csr_apply_off_f32

# eD, h phi1, h phi2 of z = h (d_int + ri d_dec), fp64. Arguments: dim, K,
# per_lane, phi1_small, phi2_small, h, ri, d_int, d_dec, eD, hphi1, hphi2,
# threads
etd2_diag_factors = _lib.etd2_diag_factors
etd2_diag_factors.restype = c_int
etd2_diag_factors.argtypes = [c_int, c_int, c_int, c_double, c_double]
etd2_diag_factors.argtypes += [POINTER(c_double)] * 7 + [c_int]

# the IMEX level sweep: fp32 entry values, fp64 sums and states. Arguments:
# levels, level bounds, nk, K, nD, nP, the mixed group (ptr, col, va, vd), the
# band (ptr, col, vb), mix, T_P, kinv, slot, den, w, c, ri, rhs, X, Xs, threads
_i, _d, _l = POINTER(c_int), POINTER(c_double), POINTER(c_longlong)
_f = POINTER(c_float)
imex_sweep_f64 = _lib.imex_sweep_f64
imex_sweep_f64.restype = c_int
imex_sweep_f64.argtypes = [c_int, _i, c_int, c_int, c_int, c_int]
imex_sweep_f64.argtypes += [_l, _i, _f, _f, _l, _i, _f, _d, _d, _d, _i, _d, _d]
imex_sweep_f64.argtypes += [c_double, c_double, _d, _d, _d, c_int]

__all__ = [
    "csr_apply_off_f32",
    "csr_apply_off_f64",
    "etd2_corrector_f32",
    "etd2_corrector_f64",
    "etd2_diag_factors",
    "etd2_predictor_f32",
    "etd2_predictor_f64",
    "imex_sweep_f64",
]
