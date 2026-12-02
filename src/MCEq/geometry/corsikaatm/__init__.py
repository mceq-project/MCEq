"""ctypes interface of the compiled CORSIKA atmosphere (density and overburden)."""

import os
import sysconfig
from ctypes import POINTER, c_double, c_int, cdll

import numpy as np

base = os.path.dirname(os.path.abspath(__file__))
suffix = sysconfig.get_config_var("EXT_SUFFIX")

for fn in os.listdir(base):
    if fn.startswith("_libcorsikaatm") and fn.endswith(suffix):
        corsika_acc = cdll.LoadLibrary(os.path.join(base, fn))
        break
else:
    raise ImportError(
        f"No _libcorsikaatm*{suffix} found in {base}. Install the compiled "
        "CORSIKA atmosphere library beside this module "
        "(`pip install -e .`)."
    )

for func in [
    corsika_acc.corsika_get_density,
    corsika_acc.planar_rho_inv,
    corsika_acc.corsika_get_m_overburden,
]:
    func.restype = c_double


def corsika_get_density(h_cm, a, b, c, t, hl):
    """Wrap arguments for ctypes function"""
    return corsika_acc.corsika_get_density(
        c_double(h_cm), a.ctypes, b.ctypes, c.ctypes, t.ctypes, hl.ctypes
    )


corsika_acc.corsika_get_density_vec.restype = None
corsika_acc.corsika_get_density_vec.argtypes = [c_int] + [POINTER(c_double)] * 7


def corsika_get_density_vec(h_cm, a, b, c, t, hl):
    """:func:`corsika_get_density` at every height of the array ``h_cm``."""
    h = np.ascontiguousarray(h_cm, dtype=np.float64)
    rho = np.empty_like(h)
    p = POINTER(c_double)
    corsika_acc.corsika_get_density_vec(
        h.size,
        *(
            np.ascontiguousarray(x, dtype=np.float64).ctypes.data_as(p)
            for x in (h, rho, a, b, c, t, hl)
        ),
    )
    return rho


def planar_rho_inv(X, cos_theta, a, b, c, t, hl):
    """Wrap arguments for ctypes function"""
    return corsika_acc.planar_rho_inv(
        c_double(X),
        c_double(cos_theta),
        a.ctypes,
        b.ctypes,
        c.ctypes,
        t.ctypes,
        hl.ctypes,
    )


def corsika_get_m_overburden(h_cm, a, b, c, t, hl):
    """Wrap arguments for ctypes function"""
    return corsika_acc.corsika_get_m_overburden(
        c_double(h_cm), a.ctypes, b.ctypes, c.ctypes, t.ctypes, hl.ctypes
    )
