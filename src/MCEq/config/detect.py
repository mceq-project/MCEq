"""Compiled-kernel, MKL and CUDA detection and kernel resolution, probed on first use and cached."""

from __future__ import annotations

import functools
import importlib.util
import os
import pathlib
import platform
import sys

#: Solver kernels and the capability each needs.
KERNELS = {
    "cpu_etd2": "has_cpu_kernels",
    "mkl_etd2": "has_mkl",
    "cuda_etd2": "has_cuda",
}

#: Short names accepted for the kernels above.
ALIASES = {
    "cpu": "cpu_etd2",
    "cuda": "cuda_etd2",
    "numpy": "cpu_etd2",
    "numpy_etd2": "cpu_etd2",
    "mkl": "mkl_etd2",
    "accelerate": "cpu_etd2",
    "accelerate_etd2": "cpu_etd2",
}

#: Order "auto" tries. CUDA is never chosen automatically: creating a GPU
#: context is slow and a matching cupy build may be missing.
AUTO_ORDER = ("cpu_etd2", "mkl_etd2")

#: The order on Windows, where ``cpu_etd2`` is built without OpenMP (MSVC)
#: and runs on one thread.
AUTO_ORDER_WINDOWS = ("mkl_etd2", "cpu_etd2")

_UNAVAILABLE = {
    "has_cuda": "CUDA unavailable. Make sure cupy is installed and a device is visible.",
    "has_mkl": "MKL unavailable. Make sure Intel MKL is installed.",
    "has_cpu_kernels": "The compiled ETD2 kernels are missing; reinstall MCEq.",
}


@functools.cache
def mkl_library_path():
    """Path `libmkl_rt` would be loaded from, whether or not it exists."""
    prefix = pathlib.Path(sys.prefix)
    tag = platform.platform()
    if "Linux" in tag:
        found = sorted((prefix / "lib").glob("libmkl_rt*"))
        return found[0] if found else prefix / "lib" / "libmkl_rt.so"
    if "macOS" in tag:
        return prefix / "lib" / "libmkl_rt.dylib"
    for directory in (prefix / "Library" / "bin", prefix / "lib"):
        if directory.exists():
            found = sorted(directory.glob("mkl_rt*.dll"))
            if found:
                return found[0]
    return pathlib.Path(os.fspath(prefix / "Library" / "bin" / "mkl_rt.dll"))


@functools.cache
def has_mkl():
    return mkl_library_path().is_file()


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


def kernel_name(value):
    """``value`` of ``config.kernel_config`` as a name of :data:`KERNELS`:
    aliases mapped and ``"auto"`` resolved. Unlike :func:`resolve_kernel` a
    named kernel is not probed, so its backend reports a missing capability.
    An assigned ``config.kernel_config`` is the plain string, so every reader
    goes through this function.
    """
    name = ALIASES.get(str(value).lower(), str(value).lower())
    return resolve_kernel(name) if name == "auto" else name


def resolve_kernel(requested):
    """Map a `kernel_config` value onto the kernel that will actually run.

    Raises when a specific kernel is named and its capability is missing.
    """
    name = ALIASES.get(str(requested).lower(), str(requested).lower())
    if name == "auto":
        order = AUTO_ORDER_WINDOWS if sys.platform == "win32" else AUTO_ORDER
        for candidate in order:
            if globals()[KERNELS[candidate]]():
                return candidate
        raise Exception(_UNAVAILABLE["has_cpu_kernels"])
    if name not in KERNELS:
        raise Exception(
            f"Unsupported integrator setting '{requested}'. "
            f"Choose one of: {', '.join(KERNELS)}."
        )
    if not globals()[KERNELS[name]]():
        raise Exception(_UNAVAILABLE[KERNELS[name]])
    return name
