"""Compiled-kernel and CUDA detection and kernel resolution, probed on first use and cached."""

from __future__ import annotations

import functools
import importlib.util
import pathlib

#: Solver kernels and the capability each needs.
KERNELS = {
    "cpu_etd2": "has_cpu_kernels",
    "cuda_etd2": "has_cuda",
}

#: Short names accepted for the kernels above.
ALIASES = {
    "cpu": "cpu_etd2",
    "cuda": "cuda_etd2",
    "numpy": "cpu_etd2",
    "numpy_etd2": "cpu_etd2",
    "mkl": "cpu_etd2",
    "mkl_etd2": "cpu_etd2",
    "accelerate": "cpu_etd2",
    "accelerate_etd2": "cpu_etd2",
}

#: The kernel of "auto". CUDA is never chosen automatically: creating a GPU
#: context is slow and a matching cupy build may be missing.
AUTO = "cpu_etd2"

_UNAVAILABLE = {
    "has_cuda": "CUDA unavailable. Make sure cupy is installed and a device is visible.",
    "has_cpu_kernels": "The compiled ETD2 kernels are missing; reinstall MCEq.",
}


@functools.cache
def has_cpu_kernels():
    """True if the compiled ETD2 extension is installed."""
    import sysconfig

    folder = pathlib.Path(__file__).parents[1] / "solvers" / "_kernels" / "etd2"
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    return any(folder.glob(f"_libetd2_kernels*{suffix}"))


@functools.cache
def has_cuda():
    """True if cupy imports and sees at least one device."""
    if importlib.util.find_spec("cupy") is None:
        return False
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def resolve_kernel(requested):
    """Map a `kernel_config` value onto the kernel that will actually run.

    Raises when a specific kernel is named and its capability is missing.
    """
    name = ALIASES.get(str(requested).lower(), str(requested).lower())
    if name == "auto":
        name = AUTO
    if name not in KERNELS:
        raise Exception(
            f"Unsupported integrator setting '{requested}'. "
            f"Choose one of: {', '.join(KERNELS)}."
        )
    if not globals()[KERNELS[name]]():
        raise Exception(_UNAVAILABLE[KERNELS[name]])
    return name
