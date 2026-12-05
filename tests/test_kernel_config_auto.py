"""``config.kernel_config`` assigned explicitly as ``"auto"`` or an alias.

An assignment stores the plain string; every reader resolves it with
:func:`MCEq.config.detect.kernel_name`.
"""

import numpy as np
import pytest

from MCEq import config, solvers
from MCEq.batch import _default_carousel_K, resolve_dtype
from MCEq.config import detect

AUTO = detect.resolve_kernel("auto")

#: Values that must run the "auto" kernel on this platform: "auto" in any
#: case, and the aliases of the CPU kernel when "auto" picks it (macOS, Linux).
EXPLICIT = ["auto", "AUTO", "Auto"] + (
    ["cpu", "numpy", "accelerate", "accelerate_etd2", "CPU_ETD2"]
    if AUTO == "cpu_etd2"
    else []
)


@pytest.mark.parametrize("value", ["auto", "AUTO", "Auto"])
def test_kernel_name_resolves_auto(value):
    assert detect.kernel_name(value) == AUTO


@pytest.mark.parametrize(("alias", "name"), sorted(detect.ALIASES.items()))
def test_kernel_name_maps_aliases(alias, name):
    assert detect.kernel_name(alias) == name
    assert detect.kernel_name(alias.upper()) == name


def test_kernel_name_keeps_named_kernels_unprobed():
    """A named kernel passes through without the availability probe, so a
    test or caller can name CUDA on a host without it."""
    assert detect.kernel_name("cuda_etd2") == "cuda_etd2"
    assert detect.kernel_name("mkl_etd2") == "mkl_etd2"


@pytest.mark.parametrize("value", EXPLICIT)
def test_make_backend_accepts_explicit_value(mceq_sib21, value):
    op = mceq_sib21._compiled_operator()
    be = solvers.make_backend(op, value)
    ref = solvers.make_backend(op, AUTO)
    try:
        assert type(be) is type(ref)
    finally:
        be.close()
        ref.close()


@pytest.mark.parametrize("value", EXPLICIT)
def test_batch_helpers_accept_explicit_value(monkeypatch, value):
    monkeypatch.setattr(config, "kernel_config", value)
    assert resolve_dtype(None) == np.float64
    assert _default_carousel_K(64) == 16


def _mu(m):
    return m.get_solution("total_mu+", mag=0) + m.get_solution("total_mu-", mag=0)


@pytest.mark.parametrize("value", EXPLICIT)
def test_solve_with_explicit_kernel_config(mceq_sib21, monkeypatch, value):
    """solve() runs and gives the result of the resolved kernel bit for bit."""
    monkeypatch.setattr(config, "kernel_config", AUTO)
    mceq_sib21.solve()
    ref = _mu(mceq_sib21)
    monkeypatch.setattr(config, "kernel_config", value)
    mceq_sib21.solve()
    got = _mu(mceq_sib21)
    assert np.all(np.isfinite(got)) and got.max() > 0
    np.testing.assert_array_equal(got, ref)


def test_solve_batch_with_auto(mceq_sib21, monkeypatch):
    conds = [{"zenith_deg": z} for z in (0.0, 45.0, 80.0)]
    monkeypatch.setattr(config, "kernel_config", AUTO)
    ref = mceq_sib21.solve_batch(conditions=conds)
    monkeypatch.setattr(config, "kernel_config", "auto")
    got = mceq_sib21.solve_batch(conditions=conds)
    for k in range(len(conds)):
        np.testing.assert_array_equal(
            got.get_solution("total_mu+", k=k), ref.get_solution("total_mu+", k=k)
        )


def test_imex_with_auto(mceq_sib21, monkeypatch):
    monkeypatch.setattr(config, "secant_1d_table", None)
    monkeypatch.setattr(config, "integrator", "imex")
    monkeypatch.setattr(config, "kernel_config", AUTO)
    mceq_sib21.solve()
    ref = _mu(mceq_sib21)
    monkeypatch.setattr(config, "kernel_config", "auto")
    mceq_sib21.solve()
    np.testing.assert_array_equal(_mu(mceq_sib21), ref)
