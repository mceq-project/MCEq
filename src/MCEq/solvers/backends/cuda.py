"""CUDA backend of the ETD2 step loop: CSR SpMM RawKernels and cupy ElementwiseKernels.

cupy and the CUDA libraries are loaded inside the functions that use them;
the kernels compile on first use.
"""

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from MCEq.operators.compiled import PATTERN_SLACK, coupled_corner, mode_pattern
from MCEq.solvers.backends.host import state_dtype
from MCEq.solvers.numerics import CORRECTOR_EXPR, PHI_C_BODY, PREDICTOR_EXPR


def _preload_nvidia_pip_libs():
    """Dlopen the CUDA 12 libraries of the nvidia-* pip wheels that are installed.

    CuPy 13 does not find them on its own; missing wheels are skipped.
    """
    import ctypes
    import importlib
    import os

    # Order matters: cublas depends on cudart, nvrtc depends on
    # nvrtc-builtins (which lives next to nvrtc itself). Load runtimes first.
    package_libs = [
        ("nvidia.cuda_runtime", "libcudart.so.12"),
        ("nvidia.cublas", "libcublasLt.so.12"),
        ("nvidia.cublas", "libcublas.so.12"),
        ("nvidia.cuda_nvrtc", "libnvrtc.so.12"),
        ("nvidia.cusparse", "libcusparse.so.12"),
    ]
    for pkg_name, libname in package_libs:
        try:
            mod = importlib.import_module(pkg_name)
        except ImportError:
            continue
        # Namespace packages (uv) have no __file__ and may span several dirs.
        if getattr(mod, "__file__", None) is not None:
            pkg_dirs = [os.path.dirname(mod.__file__)]
        else:
            pkg_dirs = list(getattr(mod, "__path__", []))
        for pkg_dir in pkg_dirs:
            candidate = os.path.join(pkg_dir, "lib", libname)
            if not os.path.isfile(candidate):
                continue
            try:
                ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass  # cupy reports the missing library itself
            break


# --------------------------------------------------------------------
# The off-diagonal SpMM ``out = int_off x + ri dec_off x`` as one CSR
# kernel that streams both operators once whatever K. One row per group of
# ``S * C`` lanes of a warp: slice ``s`` strides the row's nonzeros, column
# group ``c`` owns ``K / C`` contiguous columns of the ``(dim, K)`` C-ordered
# state, so a group reads a state row as one coalesced segment; the slices
# are summed with warp shuffles; :func:`_lane_map` picks ``(S, C)``.
# The operators are ``n_blk`` diagonal blocks with one sparsity pattern each
# (the modes of a 2D operator, else ``n_blk = 1``), stored once.
# Groups walk tiles of ``_SPMM_TILE`` pattern rows through every block in
# turn, so a tile's indices are read from cache after the first block.
# With ``acc`` the product is added to ``y`` (the Legendre continuous-loss
# band, with an empty B).
# --------------------------------------------------------------------
_CSR_SPMM_SRC = r"""
template <typename T, int KC>
__device__ __forceinline__ void load_chunk(const T* __restrict__ p, T (&v)[KC])
{
    if constexpr (sizeof(T) == 8 && KC % 2 == 0) {
        #pragma unroll
        for (int i = 0; i < KC; i += 2) {
            const double2 q = *reinterpret_cast<const double2*>(p + i);
            v[i] = q.x; v[i + 1] = q.y;
        }
    } else if constexpr (sizeof(T) == 4 && KC % 4 == 0) {
        #pragma unroll
        for (int i = 0; i < KC; i += 4) {
            const float4 q = *reinterpret_cast<const float4*>(p + i);
            v[i] = q.x; v[i + 1] = q.y; v[i + 2] = q.z; v[i + 3] = q.w;
        }
    } else if constexpr (sizeof(T) == 4 && KC % 2 == 0) {
        #pragma unroll
        for (int i = 0; i < KC; i += 2) {
            const float2 q = *reinterpret_cast<const float2*>(p + i);
            v[i] = q.x; v[i + 1] = q.y;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < KC; ++i) v[i] = p[i];
    }
}

// acc[i] = sum over the row's nonzeros of data[j] * x[indices[j], c*KC + i],
// summed over the S slices into the lanes with s == 0 (lane < C). The values
// are read as V and widened to the state type T before the product.
template <typename T, typename V, int K, int S, int C>
__device__ __forceinline__ void row_dot(const int* __restrict__ indptr,
                                        const int* __restrict__ indices,
                                        const V* __restrict__ data,
                                        const T* __restrict__ x,
                                        const int row, const bool active,
                                        const int lane, T (&acc)[K / C])
{
    constexpr int LPR = S * C, KC = K / C;
    const int s = lane / C, c = lane % C;
    #pragma unroll
    for (int i = 0; i < KC; ++i) acc[i] = T(0);
    const int start = active ? indptr[row] : 0;
    const int end = active ? indptr[row + 1] : 0;
    T v[KC];
    for (int j = start + s; j < end; j += S) {
        load_chunk<T, KC>(x + (size_t)indices[j] * K + c * KC, v);
        const T a = T(data[j]);
        #pragma unroll
        for (int i = 0; i < KC; ++i) acc[i] += a * v[i];
    }
    #pragma unroll
    for (int off = LPR / 2; off >= C; off >>= 1) {
        #pragma unroll
        for (int i = 0; i < KC; ++i)
            acc[i] += __shfl_down_sync(0xffffffffu, acc[i], off, LPR);
    }
}

// y = acc y + A x + ri B x over (n_blk * N, K) C-ordered x and y. A and B are n_blk
// diagonal blocks of N rows with one pattern (ip, idx) each; block b's values
// start at b * nnz. ri is read as ri[k * ri_stride]: stride 0 for one shared
// value, 1 for one per lane. Every lane of a warp reaches the shuffles
// (inactive rows sum nothing).
template <typename T, typename V, int K, int S, int C>
__global__ void csr_spmm_off(const int N, const int n_blk, const int tile,
                             const int* __restrict__ ipA,
                             const int* __restrict__ idxA,
                             const V* __restrict__ dA, const int nnzA,
                             const int* __restrict__ ipB,
                             const int* __restrict__ idxB,
                             const V* __restrict__ dB, const int nnzB,
                             const T* __restrict__ x,
                             const T* __restrict__ ri, const int ri_stride,
                             const int acc, T* __restrict__ y)
{
    constexpr int LPR = S * C, KC = K / C;
    const int lane = threadIdx.x & (LPR - 1);
    const int g = (blockIdx.x * blockDim.x + threadIdx.x) / LPR;
    // group g -> tile t, block b, pattern row i
    const int per_tile = tile * n_blk;
    const int t = g / per_tile, b = (g % per_tile) / tile, i = t * tile + g % tile;
    const bool active = i < N;
    const T* xb = x + (size_t)b * N * K;
    T accA[KC], accB[KC];
    row_dot<T, V, K, S, C>(ipA, idxA, dA + (size_t)b * nnzA, xb, i, active, lane, accA);
    row_dot<T, V, K, S, C>(ipB, idxB, dB + (size_t)b * nnzB, xb, i, active, lane, accB);
    if (active && lane < C) {
        const size_t row = (size_t)b * N + i;
        #pragma unroll
        for (int q = 0; q < KC; ++q) {
            const int k = lane * KC + q;
            y[row * K + k] = (acc ? y[row * K + k] : T(0)) + (accA[q] + ri[k * ri_stride] * accB[q]);
        }
    }
}
"""

#: Threads per block of the SpMM kernel; ``S * C`` divides it.
_SPMM_BLOCK = 256

#: Pattern rows per tile of the SpMM kernel's row order.
_SPMM_TILE = 256

#: ``(S, C)`` of the SpMM kernel per state itemsize and K (powers of two),
#: tuned on an RTX 3090 with the 2D production operators; :func:`_lane_map`
#: narrows S for shorter rows.
_LANE_MAPS = {
    8: {
        1: (16, 1),
        2: (16, 2),
        4: (8, 4),
        8: (4, 8),
        16: (4, 8),
        32: (2, 16),
        64: (2, 16),
    },
    4: {
        1: (32, 1),
        2: (32, 1),
        4: (32, 1),
        8: (16, 2),
        16: (8, 4),
        32: (4, 8),
        64: (4, 8),
    },
}


def _lane_map(K, itemsize, row_nnz=None):
    """``(S, C)`` for ``K`` state columns: the :data:`_LANE_MAPS` entry, else
    ``(16, 1)``; ``S`` is halved while a lane would get fewer than 16
    nonzeros of a row (4 at ``K = 1``, where every lane loads one value per
    nonzero), ``row_nnz`` the nonzeros per row of both operators together."""
    S, C = _LANE_MAPS[itemsize].get(K, (16, 1))
    per_lane = 4 if K == 1 else 16
    while row_nnz is not None and S > 1 and per_lane * S > row_nnz:
        S //= 2
    return S, C


_SPMM_KERNELS = {}


def _spmm_kernel(cp, dtype, K, row_nnz=None, value_dtype=None):
    """The compiled ``csr_spmm_off<T, V, K, S, C>`` of :data:`_CSR_SPMM_SRC` (state
    ``dtype``, operator values ``value_dtype``, default the state's) and its
    lanes per row; cached per process."""
    dtype = np.dtype(dtype)
    value_dtype = dtype if value_dtype is None else np.dtype(value_dtype)
    S, C = _lane_map(K, dtype.itemsize, row_nnz)
    key = (dtype, value_dtype, int(K), S, C)
    if key not in _SPMM_KERNELS:
        T, V = ({8: "double", 4: "float"}[d.itemsize] for d in (dtype, value_dtype))
        name = f"csr_spmm_off<{T},{V},{K},{S},{C}>"
        mod = cp.RawModule(
            code=_CSR_SPMM_SRC, options=("-std=c++17",), name_expressions=(name,)
        )
        _SPMM_KERNELS[key] = (mod.get_function(name), S * C)
    return _SPMM_KERNELS[key]


class _DeviceCsr:
    """The three arrays of a CSR matrix on the device, ``data`` in the
    operator value dtype; with a ``pattern`` of
    :func:`~MCEq.operators.compiled.mode_pattern` the shared pattern once and
    every block's values on it. ``nnz`` is per block."""

    def __init__(self, cp, csr, dtype, pattern=None):
        if pattern is None:
            indptr, indices, data = csr.indptr, csr.indices, csr.data
        else:
            indptr, indices, (data,) = pattern
            data = data.ravel()
        self.nnz = int(indices.size)
        self.indptr = cp.asarray(indptr, dtype=cp.int32)
        self.indices = cp.asarray(indices, dtype=cp.int32)
        self.data = cp.asarray(data, dtype=dtype)


def left_matmul(matrix, plane, out=None):
    """The device form of :func:`MCEq.solvers.numerics.left_matmul`; ``out``
    may be ``plane`` (in place)."""
    import cupy as cp

    plane_2d = plane.reshape(plane.shape[0], -1)
    if out is None:
        return (matrix @ plane_2d).reshape((matrix.shape[0],) + plane.shape[1:])
    res = out.reshape(matrix.shape[0], -1)
    if cp.may_share_memory(res, plane_2d):
        res[...] = matrix @ plane_2d
    else:
        cp.matmul(matrix, plane_2d, out=res)
    return out


class CudaSpmm:
    """``out = acc out + int_off x + ri dec_off x``, the off-diagonal product
    ``F = N x`` of the ETD2 step (:ref:`solver-math`, stages 2 and 4), on the
    device with the SpMM kernel: the counterpart of
    :class:`MCEq.solvers.backends.host.CsrApplyOff`, with the same shared
    mode pattern when the matrices are ``n_k`` diagonal blocks of (nearly)
    one pattern. Values in ``value_dtype``, state in ``dtype``."""

    def __init__(self, cp, int_off, dec_off, dtype, value_dtype=None, n_k=1):
        self.cp, self.dtype = cp, np.dtype(dtype)
        self.value_dtype = self.dtype if value_dtype is None else np.dtype(value_dtype)
        mats = [sp.csr_matrix(m) for m in (int_off, dec_off)]
        patterns = [None, None]
        if n_k > 1:
            patterns = [mode_pattern([m], n_k, PATTERN_SLACK) for m in mats]
        if None in patterns:
            n_k, patterns = 1, [None, None]
        self.n_blk = n_k
        self.A, self.B = (
            _DeviceCsr(cp, m, self.value_dtype, p) for m, p in zip(mats, patterns)
        )
        self.K = None
        self._ri = cp.zeros((), dtype=self.dtype)  # filled on the device, no upload

    def bind(self, dim, K, nsteps=0):
        """Compile the kernel for ``(dim, K)`` buffers and set its launch."""
        N = dim // self.n_blk
        A, B = self.A, self.B
        self._fn, lanes = _spmm_kernel(
            self.cp, self.dtype, K, (A.nnz + B.nnz) / N, self.value_dtype
        )
        groups = -(-N // _SPMM_TILE) * _SPMM_TILE * self.n_blk
        self._grid = (-(-groups * lanes // _SPMM_BLOCK),)
        self._args = (np.int32(N), np.int32(self.n_blk), np.int32(_SPMM_TILE)) + tuple(
            v for m in (A, B) for v in (m.indptr, m.indices, m.data, np.int32(m.nnz))
        )
        self.K = K

    def __call__(self, x, out, ri, accumulate=False):
        """``ri``: device array in the state dtype, 0-d or ``(K,)`` per lane."""
        stride = np.int32(0 if ri.ndim == 0 else 1)
        self._fn(
            self._grid,
            (_SPMM_BLOCK,),
            (*self._args, x, ri, stride, np.int32(accumulate), out),
        )

    def product(self, x, ri=0.0, out=None):
        """``int_off x + ri dec_off x`` of a ``(dim, K)`` device array, scalar
        ``ri``, as a new array or added to ``out``."""
        x = self.cp.ascontiguousarray(x, dtype=self.dtype)
        if self.K != x.shape[1]:
            self.bind(*x.shape)
        acc = out is not None
        if not acc:
            out = self.cp.empty_like(x)
        self._ri.fill(ri)
        self(x, out, self._ri, acc)
        return out


# --------------------------------------------------------------------
# cupy ElementwiseKernels of the CUDA backend
# --------------------------------------------------------------------
_CUDA_ETD2_KERNELS = None


def _build_cuda_etd2_kernels(cp):
    """The cupy ElementwiseKernels of the driver stages, formatted from
    :mod:`MCEq.solvers.numerics`.

    ``diag_factors`` evaluates in fp64 and writes the state dtype ``T``;
    ``d_int, d_dec`` broadcast against scalar ``h``/``ri`` (shared path) or
    ``(1, K)`` rows (per lane). The state stages broadcast a ``(dim, 1)``
    factor over the ``(dim, K)`` state.
    """
    diag_factors = cp.ElementwiseKernel(
        "float64 d_int, float64 d_dec, float64 h, float64 ri",
        "T eD, T hphi1, T hphi2",
        f"""
        const double z = h * (d_int + ri * d_dec);
        {PHI_C_BODY}
        eD = (T)e;
        hphi1 = (T)(h * p1);
        hphi2 = (T)(h * p2);
        """,
        "mceq_etd2_diag_factors",
    )
    predictor = cp.ElementwiseKernel(
        "T eD, T x, T hphi1, T F",
        "T a",
        f"a = {PREDICTOR_EXPR};",
        "mceq_etd2_predictor",
    )
    corrector = cp.ElementwiseKernel(
        "T a, T F_a, T F, T hphi2",
        "T x",
        f"x = {CORRECTOR_EXPR};",
        "mceq_etd2_corrector",
    )
    return SimpleNamespace(
        diag_factors=diag_factors,
        predictor=predictor,
        corrector=corrector,
    )


def _cuda_etd2_kernels():
    """The kernels of :func:`_build_cuda_etd2_kernels`, built once."""
    global _CUDA_ETD2_KERNELS
    if _CUDA_ETD2_KERNELS is None:
        import cupy as cp

        _CUDA_ETD2_KERNELS = _build_cuda_etd2_kernels(cp)
    return _CUDA_ETD2_KERNELS


class CudaBackend:
    """Stage execution on the device for :func:`MCEq.solvers.etd2.etd2_driver`.

    Uploads the split of the compiled operator ``op`` once: the off-diagonal
    CSR arrays (and a Legendre operator's ``band_off``) in ``operator_dtype``
    (default: the state ``dtype``; float32 under a float64 state halves the
    bytes the SpMM streams), the diagonals in fp64. When both off-diagonal
    matrices are ``n_k`` diagonal blocks of (nearly) one pattern, a shared
    pattern is kept (:class:`CudaSpmm`). The stages are the CSR SpMM of
    :func:`_spmm_kernel`, cublas GEMMs and the fused kernels of
    :func:`_cuda_etd2_kernels`, in the order of
    :class:`MCEq.solvers.backends.host.HostBackend`; the diagonals and the
    phi factors are evaluated in fp64 and cast on the way out.
    """

    def __init__(self, op, device_id=0, dtype=np.float64, operator_dtype=None):
        _preload_nvidia_pip_libs()
        try:
            import cupy as cp
        except ImportError as e:
            raise RuntimeError(
                "CudaBackend: CuPy is not available. Install a build of "
                "cupy matching your CUDA runtime."
            ) from e
        dtype = state_dtype(dtype)
        val = dtype if operator_dtype is None else state_dtype(operator_dtype)
        if val.itemsize > dtype.itemsize:
            raise ValueError("operator precision above the state precision")
        self.op = op
        self.name = "cuda"
        self.cp = self.xp = cp
        self.dtype = dtype.type
        self.value_dtype = val
        self.device_id = int(device_id)
        cp.cuda.Device(self.device_id).use()
        self._off = CudaSpmm(cp, op.int_off, op.dec_off, dtype, val, op.n_modes)
        self._band = None
        if op.band_off is not None:
            empty = sp.csr_matrix(op.band_off.shape)
            self._band = CudaSpmm(cp, op.band_off, empty, dtype, val, op.n_modes)
        self.d_int = cp.asarray(op.d_int, dtype=cp.float64)
        self.d_dec = cp.asarray(op.d_dec, dtype=cp.float64)
        self._kernels = _cuda_etd2_kernels()
        self._coupling = None
        self._zero = cp.zeros((), dtype=dtype)

    def bind(self, dim, K, per_lane, nsteps):
        cp, dtype = self.cp, self.dtype
        cp.cuda.Device(self.device_id).use()
        self._per_lane = per_lane
        self._state = tuple(cp.empty((dim, K), dtype=dtype) for _ in range(4))
        self._off.bind(dim, K)
        if self._band is not None:
            self._band.bind(dim, K)
        # (dim, 1) for one shared integration path, (dim, K) for one per lane;
        # either broadcasts over the state in the two elementwise stages.
        self._factors = tuple(
            cp.empty((dim, K if per_lane else 1), dtype=dtype) for _ in range(3)
        )
        self._diag = (self.d_int[:, None], self.d_dec[:, None])
        # the corner's diagonals lam_j D0_i, broadcast over the lane axis
        self._corner_diag = None
        if self.op.layout.coupled:
            self._corner_diag = tuple(
                cp.asarray(d, dtype=cp.float64)[:, :, None]
                for d in self.op.exact_slot_diagonals
            )

    def coupling(self):
        """``W, V, Vi`` of the compiled operator on the device, in the state
        dtype."""
        if self._coupling is None:
            c = self.op.coupling
            self._coupling = tuple(
                self.cp.asarray(m, dtype=self.dtype) for m in (c.W, c.V, c.Vi)
            )
        return self._coupling

    def state_buffers(self, dim, K):
        return self._state

    def apply_band(self, x, out):
        """``out += band_off x``: the continuous-loss off-diagonal of a
        Legendre operator."""
        self._band(x, out, self._zero, accumulate=True)

    def apply_off(self, x, out, ri):
        """``out = int_off x + ri dec_off x`` in one launch. ``ri`` is a
        device array in the state dtype, 0-d for a shared path or ``(K,)``
        per lane."""
        self._off(x, out, ri)

    left_matmul = staticmethod(left_matmul)

    def diag_factors(self, h, ri):
        """``eD, h phi1, h phi2`` of ``h (d_int + ri d_dec)``, broadcastable
        to (dim, K); on the sec(theta) corner the factors of ``h lam_j D0_i``.
        Evaluated in fp64, written in the state dtype."""
        d_int, d_dec = self._diag
        if self._per_lane:
            h, ri = h[None, :], ri[None, :]
        self._kernels.diag_factors(d_int, d_dec, h, ri, *self._factors)
        if self._corner_diag is not None:
            corners = (coupled_corner(self.op.layout, f) for f in self._factors)
            self._kernels.diag_factors(*self._corner_diag, h, ri, *corners)
        return self._factors

    def scale_diagonals(self, s):
        """Diagonals ``s d_int``, ``s d_dec`` of the column-scaled operator,
        ``s`` of shape ``(dim,)`` or ``(dim, K)`` (per lane); ``None``
        restores the operator's own."""
        if s is None:
            self._diag = (self.d_int[:, None], self.d_dec[:, None])
            return
        s = self.cp.asarray(s, dtype=self.cp.float64)
        if s.ndim == 1:
            s = s[:, None]
        self._diag = (self.d_int[:, None] * s, self.d_dec[:, None] * s)

    def predictor(self, eD, x, hphi1, F, out):
        self._kernels.predictor(eD, x, hphi1, F, out)

    def corrector(self, a, F_a, F, hphi2, out):
        self._kernels.corrector(a, F_a, F, hphi2, out)

    def asarray(self, a, dtype=None):
        return self.cp.asarray(a, dtype=self.dtype if dtype is None else dtype)

    def to_host(self, a):
        return self.cp.asnumpy(a).astype(np.float64, copy=False)

    def synchronize(self):
        self.cp.cuda.Stream.null.synchronize()

    def close(self):
        self._state = self._factors = self._diag = self._corner_diag = None
        self._coupling = None
