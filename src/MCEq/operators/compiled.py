"""Diagonal/off-diagonal split and secant layout of the operator for the ETD2RK step loop.

The off-diagonals are CSR with every row's nonzeros kept in build order, also
after the layout permutation, so every backend sums the same products in the
same order. The math is in :ref:`solver-math`.
"""

from types import SimpleNamespace

import numpy as np
import scipy.linalg
import scipy.sparse as sp


def split_diagonal(int_m, dec_m):
    """``(d_int, d_dec, int_off, dec_off)``: the diagonals of A and B and
    their off-diagonal remainders (explicit zeros dropped)."""
    d_int = int_m.diagonal()
    d_dec = dec_m.diagonal()
    int_off = int_m - sp.diags(d_int, format=int_m.format)
    dec_off = dec_m - sp.diags(d_dec, format=dec_m.format)
    int_off.eliminate_zeros()
    dec_off.eliminate_zeros()
    return d_int, d_dec, int_off, dec_off


def identity_layout(dim):
    """The layout of the paraxial kernels: the state as built, no coupling."""
    return SimpleNamespace(
        n_k=1, N=dim, n_P=0, n_g=0, perm=None, inv_perm=None, coupled=False
    )


def secant_layout(sec_ops, dim):
    """Low-E-first state layout of the secant kernels.

    The state is ``(n_k, N)`` row-major over (Legendre mode, species x
    energy). The coupling acts on the modes ``P`` (the leading dense block
    of the l grid) and on the low-E columns ``g``. Moving ``g`` to the
    front of every mode block, ``x' = x[perm]``, makes the coupled plane
    the corner block ``x'.reshape(n_k, N)[:n_P, :n_g]``: a strided view,
    so the step needs no gather and no scatter. Returns a namespace with
    ``n_k, N, n_P, n_g, perm, inv_perm, coupled``.
    """
    n_k = int(sec_ops["n_k"])
    N = dim // n_k
    if n_k * N != dim:
        raise ValueError(f"secant_layout: dim {dim} is not divisible by n_k {n_k}")
    P = np.asarray(sec_ops["P"])
    g = np.asarray(sec_ops["low_e_idx"])
    if not np.array_equal(P, np.arange(len(P))):
        raise ValueError(
            "secant_layout: the coupled modes must be the leading block of "
            "the mode axis (P == arange(n_P))"
        )
    if g.size and not np.all(np.diff(g) > 0):
        raise ValueError("secant_layout: low_e_idx must be sorted and unique")
    order = np.concatenate([g, np.setdiff1d(np.arange(N), g)])
    perm = (np.arange(n_k)[:, None] * N + order[None, :]).ravel()
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(dim)
    return SimpleNamespace(
        n_k=n_k,
        N=N,
        n_P=len(P),
        n_g=len(g),
        perm=perm,
        inv_perm=inv_perm,
        coupled=True,
    )


def coupled_corner(layout, a):
    """The coupled plane of a state-shaped array ``a`` as a strided view:
    ``a.reshape(n_k, N, ...)[:n_P, :n_g]`` for ``a`` of shape ``(dim,)`` or
    ``(dim, K)``."""
    return a.reshape((layout.n_k, layout.N) + a.shape[1:])[: layout.n_P, : layout.n_g]


def secant_coupling(sec_ops, schur=False):
    """The mode-coupling operators of the coupled corner in a real basis of
    ``S_P = I + T_PP`` (see :mod:`MCEq.operators.secant`), as contiguous fp64
    arrays: ``V``, ``Vi``, ``lam`` (the basis, its inverse and the exactly
    integrated diagonal) and ``W = [S_P V | T_P[:, P^c]]`` of shape
    ``(n_P, n_k)``, which maps the low-E block of the state onto the corner
    of the operand ``S Phi``. The basis is the eigenbasis of ``sec_ops``, or
    with ``schur=True`` the orthogonal real Schur basis ``S_P = V R V^T``,
    ``lam = diag(R)``, whose strictly upper part joins the remainder."""
    V, Vi, lam, T_P = (
        np.ascontiguousarray(sec_ops[k], dtype=np.float64)
        for k in ("V", "Vi", "lam", "T_P")
    )
    n_P = V.shape[0]
    if schur:
        R, V = scipy.linalg.schur(np.eye(n_P) + T_P[:, :n_P], output="real")
        Vi, lam = np.ascontiguousarray(V.T), np.diag(R).copy()
    W = np.hstack([V + T_P[:, :n_P] @ V, T_P[:, n_P:]])
    return SimpleNamespace(V=V, Vi=Vi, lam=lam, W=np.ascontiguousarray(W))


#: Largest fraction by which a shared mode pattern may exceed the fullest
#: block (:func:`mode_pattern`); above it a backend keeps the full CSR.
PATTERN_SLACK = 0.05


def couples_modes(m, block_size):
    """Whether a CSR entry connects different angular modes."""
    if m.shape[0] == block_size:
        return False
    for start in range(0, m.shape[0], block_size):
        stop = start + block_size
        cols = m.indices[m.indptr[start] : m.indptr[stop]]
        if cols.size and (cols.min() < start or cols.max() >= stop):
            return True
    return False


def mode_pattern(mats, n_k, slack=None):
    """One CSR pattern for the ``n_k`` diagonal blocks of the sparse
    matrices ``mats``, block diagonal over ``n_k`` angular modes of ``N``
    states (``n_k = 1``: the matrices themselves).

    Returns ``(indptr, indices, values)``: the union of the entries of all
    matrices and blocks, sorted by row and column (int64, int32), and the
    values ``(len(mats), n_k, nnz)`` (fp64), zero where a block lacks an
    entry. With ``slack``: None if an entry couples two modes or the union
    outgrows the fullest block by that fraction; without, such an entry
    raises.
    """
    dim = mats[0].shape[0]
    N = dim // n_k
    single = n_k == 1 and len(mats) == 1
    canonical = []
    for m in mats:
        m = sp.csr_matrix(m, dtype=np.float64, copy=single)
        m.sum_duplicates()
        m.eliminate_zeros()
        if couples_modes(m, N):
            if slack is not None:
                return None
            raise ValueError("mode_pattern: an entry couples two angular modes")
        canonical.append(m)

    # A single 1D operator already is its own union, in CSR order.
    if single:
        m = canonical[0]
        return (
            np.ascontiguousarray(m.indptr, dtype=np.int64),
            np.ascontiguousarray(m.indices, dtype=np.int32),
            np.ascontiguousarray(m.data)[None, None, :],
        )

    def block(m, k):
        lo, hi = m.indptr[k * N], m.indptr[(k + 1) * N]
        indptr = m.indptr[k * N : (k + 1) * N + 1] - lo
        return sp.csr_matrix(
            (m.data[lo:hi], m.indices[lo:hi] - k * N, indptr), shape=(N, N)
        )

    blocks = [[block(m, k) for k in range(n_k)] for m in canonical]
    union = sp.csr_matrix((N, N))
    for b in (b for part in blocks for b in part):
        union = union + abs(b).sign()
    union.sum_duplicates()
    fullest = max(b.nnz for part in blocks for b in part)
    if slack is not None and union.nnz > (1 + slack) * fullest:
        return None
    # positions + 1 of the union entries; the elementwise product with a
    # block keeps exactly the block's entries, in the same order
    position_plus_one = sp.csr_matrix(
        (np.arange(1, union.nnz + 1, dtype=np.float64), union.indices, union.indptr),
        shape=(N, N),
    )
    values = np.zeros((len(mats), n_k, union.nnz))
    for i, part in enumerate(blocks):
        for k, b in enumerate(part):
            # Every block is a sorted subset of the union. A full block
            # already has all its entries in the right positions.
            if b.nnz == union.nnz:
                values[i, k] = b.data
                continue
            pos = position_plus_one.multiply(abs(b).sign()).tocsr()
            pos.sum_duplicates()
            values[i, k, pos.data.astype(np.int64) - 1] = b.data
    return (
        np.ascontiguousarray(union.indptr, dtype=np.int64),
        np.ascontiguousarray(union.indices, dtype=np.int32),
        values,
    )


def _permute_csr(off, perm, inv_perm):
    """Symmetric row/column permutation of a CSR matrix that keeps each
    row's nonzeros in their original order."""
    off = off.tocsr()[perm]
    return sp.csr_matrix((off.data, inv_perm[off.indices], off.indptr), shape=off.shape)


class CompiledOperator:
    """The ETD2RK operator, assembled for the step loop (read-only).

    Attributes:
      dim: state dimension (``n_k * dim_states`` for 2D databases).
      d_int, d_dec: ``(dim,)`` fp64 diagonals of A and B in the layout.
      int_off, dec_off: CSR off-diagonals in the layout, preserving the
        original within-row entry order (column indices need not be sorted).
      layout: :func:`identity_layout` or :func:`secant_layout` namespace.
      coupling: :func:`secant_coupling` namespace, or ``None`` (paraxial).
      sec_ops: the operator set the coupling was built from (identity is
        the cache key of the device copies), or ``None``.
      band_off, mode_mix: with a Legendre database, the continuous-loss
        off-diagonal (kept out of ``int_off``) and the ``(n_D, n_D)``
        removal of backward production applied to the leading modes of
        ``int_off x + ri dec_off x``; ``None`` otherwise.
    """

    def __init__(
        self,
        d_int,
        d_dec,
        int_off,
        dec_off,
        layout,
        coupling,
        sec_ops,
        band_off=None,
        mode_mix=None,
    ):
        self.dim = int(d_int.shape[0])
        self.band_off = band_off
        self.mode_mix = mode_mix
        self.d_int = np.ascontiguousarray(d_int, dtype=np.float64)
        self.d_dec = np.ascontiguousarray(d_dec, dtype=np.float64)
        self.int_off = int_off
        self.dec_off = dec_off
        self.layout = layout
        self.coupling = coupling
        self.sec_ops = sec_ops

    @property
    def coupled(self):
        return self.coupling is not None

    @property
    def n_modes(self):
        """Angular mode blocks of the state, 1 on 1D runs; the off-diagonals
        are block diagonal over them."""
        # the secant layout carries n_k; a Legendre mode_mix has dim = n_k N
        if self.layout.n_k > 1:
            return self.layout.n_k
        if self.mode_mix is not None:
            return self.dim // self.mode_mix.N
        return 1

    @property
    def split(self):
        return self.d_int, self.d_dec, self.int_off, self.dec_off

    @property
    def corner_diagonals(self):
        """``(d_int, d_dec)`` on the coupled plane, ``(n_P, n_g)`` fp64
        arrays: the l-dependent diagonal of the coupled modes."""
        return tuple(
            np.ascontiguousarray(coupled_corner(self.layout, d))
            for d in (self.d_int, self.d_dec)
        )

    @property
    def exact_slot_diagonals(self):
        """``(L_int, L_dec)``, ``(n_P, n_g)`` fp64 arrays: the diagonal of
        the exactly integrated coupled operator in the coupling basis.
        ``L_dec = lam_j d_dec_0i`` with ``D0`` the l = 0 row of the
        diagonals; ``L_int = lam_j d_int_0i`` plus the basis diagonal
        of the l-dependent part of ``d_int`` on the corner (the muon
        multiple-scattering damping), so that only its mode mixing is left
        to the remainder (:ref:`solver-math`)."""
        lay, c = self.layout, self.coupling
        lam = c.lam[:, None]
        d_int0, d_dec0 = (
            d.reshape(lay.n_k, lay.N)[0, : lay.n_g][None, :]
            for d in (self.d_int, self.d_dec)
        )
        delta = coupled_corner(lay, self.d_int) - d_int0
        # diagonal of Vi diag(delta_i) V for every column i
        damping = (c.Vi * c.V.T) @ delta * lam
        return (lam * d_int0 + damping, lam * d_dec0)


def compile_operator(int_m, dec_m, sec_ops=None, band=None, mode_mix=None):
    """Assemble the ETD2RK operator from the matrices of ``MatrixBuilder``.

    Args:
      int_m, dec_m: interaction and decay matrices in the state's own order.
      sec_ops: sec(theta) operator set of :mod:`MCEq.operators.secant`; the
        split is then permuted into the layout of :func:`secant_layout` and
        the coupling operators attached. ``None``: paraxial transport.
      band, mode_mix: Legendre databases only. ``int_m`` is then the
        hadronic part (``MatrixBuilder.int_m_hadr``) and ``band`` the
        continuous-loss band; the band's diagonal joins ``d_int`` and its
        off-diagonal bypasses ``mode_mix``, since energy loss does not
        change the direction.
    """
    d_int, d_dec, int_off, dec_off = split_diagonal(int_m, dec_m)
    band_off = None
    if band is not None:
        d_band, _, band_off, _ = split_diagonal(band, band)
        d_int = d_int + d_band
    dim = int(d_int.shape[0])
    if sec_ops is None:
        layout, coupling = identity_layout(dim), None
        int_off, dec_off = int_off.tocsr(), dec_off.tocsr()
        band_off = None if band_off is None else band_off.tocsr()
    else:
        layout, coupling = secant_layout(sec_ops, dim), secant_coupling(sec_ops)
        perm, inv_perm = layout.perm, layout.inv_perm
        d_int, d_dec = d_int[perm], d_dec[perm]
        int_off = _permute_csr(int_off, perm, inv_perm)
        dec_off = _permute_csr(dec_off, perm, inv_perm)
        if band_off is not None:
            band_off = _permute_csr(band_off, perm, inv_perm)
    op = CompiledOperator(
        d_int, d_dec, int_off, dec_off, layout, coupling, sec_ops, band_off, mode_mix
    )
    if op.coupled and op.exact_slot_diagonals[0].max() > 0:
        # The eigenvectors of a near-degenerate cluster of S_P are arbitrary;
        # a skewed basis turns part of the multiple-scattering damping into
        # an exactly integrated growth. In the orthogonal Schur basis the
        # damping slot is a convex combination of the mode damping.
        eig_max = op.exact_slot_diagonals[0].max()
        op.coupling = secant_coupling(sec_ops, schur=True)
        if op.exact_slot_diagonals[0].max() >= eig_max:
            op.coupling = coupling
    return op
