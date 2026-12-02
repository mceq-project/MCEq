/* The IMEX level sweep (MCEq.solvers.imex.LevelSweep), threaded over the
 * states of a level. States are in level order, arrays (N, nk, K) row-major,
 * entry values (nnz, nk). For a state r and mode l:
 *
 *     p = sum_e (va_e + ri vd_e) Xs[col_e]      (mixed group)
 *     q = sum_e vb_e Xs[col_e]                  (band)
 *     z = (rhs + c (mix p + q)) / den           (mix on the leading nD modes)
 *
 * and for a state of the sec(theta) corner (slot >= 0), u = T_P z,
 * y = Kinv u, X = z + c w y, Xs = X + y on the leading nP modes; else
 * X = Xs = z.
 *
 * This code is part of MCEq https://github.com/mceq-project/MCEq licensed
 * under the BSD 3-clause.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "blocks.h"

/* Columns per tile: the per-state scratch is (nk, KT). */
#define KT 16

typedef struct
{
    int a, e, rows, nk, K, nD, nP;
    const int64_t *m_ptr, *b_ptr;
    const int *m_col, *b_col, *slot;
    const double *va, *vd, *vb, *mix, *tp, *kinv, *den, *w, *rhs;
    double c, ri;
    double *X, *Xs, *scratch;
} sweep_args;

/* Scratch doubles of one block: p, q, z (nk, KT) and u, y (nP, KT). */
#define SCRATCH(nk, nP) ((size_t)KT * (3 * (nk) + 2 * (nP)))

static void sweep_rows(const sweep_args *s, int r0, int r1, double *buf)
{
    const int nk = s->nk, K = s->K, nD = s->nD, nP = s->nP;
    double *p = buf, *q = p + nk * KT, *z = q + nk * KT, *u = z + nk * KT;
    double *y = u + nP * KT;
    for (int r = r0; r < r1; ++r)
        for (int k0 = 0; k0 < K; k0 += KT)
        {
            const int kt = K - k0 < KT ? K - k0 : KT;
            for (int i = 0; i < nk * KT; ++i)
                p[i] = q[i] = 0.0;
            for (int64_t e = s->m_ptr[r]; e < s->m_ptr[r + 1]; ++e)
            {
                const double *x = s->Xs + (size_t)s->m_col[e] * nk * K + k0;
                for (int l = 0; l < nk; ++l)
                {
                    const double v = s->va[e * nk + l] + s->ri * s->vd[e * nk + l];
                    for (int k = 0; k < kt; ++k)
                        p[l * KT + k] += v * x[(size_t)l * K + k];
                }
            }
            for (int64_t e = s->b_ptr[r]; e < s->b_ptr[r + 1]; ++e)
            {
                const double *x = s->Xs + (size_t)s->b_col[e] * nk * K + k0;
                for (int l = 0; l < nk; ++l)
                {
                    const double v = s->vb[e * nk + l];
                    for (int k = 0; k < kt; ++k)
                        q[l * KT + k] += v * x[(size_t)l * K + k];
                }
            }
            for (int l = 0; l < nk; ++l)
            {
                const size_t d = (size_t)r * nk + l;
                for (int k = 0; k < kt; ++k)
                {
                    double pm = p[l * KT + k];
                    if (l < nD)
                    {
                        pm = 0.0;
                        for (int j = 0; j < nD; ++j)
                            pm += s->mix[l * nD + j] * p[j * KT + k];
                    }
                    z[l * KT + k] = (s->rhs[d * K + k0 + k] +
                                     s->c * (pm + q[l * KT + k])) /
                                    s->den[d];
                }
            }
            const int sl = s->slot[r];
            if (sl >= 0)
            {
                const double *ki = s->kinv + (size_t)sl * nP * nP;
                for (int i = 0; i < nP; ++i)
                    for (int k = 0; k < kt; ++k)
                    {
                        double v = 0.0;
                        for (int l = 0; l < nk; ++l)
                            v += s->tp[i * nk + l] * z[l * KT + k];
                        u[i * KT + k] = v;
                    }
                for (int i = 0; i < nP; ++i)
                    for (int k = 0; k < kt; ++k)
                    {
                        double v = 0.0;
                        for (int j = 0; j < nP; ++j)
                            v += ki[i * nP + j] * u[j * KT + k];
                        y[i * KT + k] = v;
                    }
            }
            for (int l = 0; l < nk; ++l)
            {
                const size_t d = (size_t)r * nk + l;
                for (int k = 0; k < kt; ++k)
                {
                    double x = z[l * KT + k], xs = x;
                    if (sl >= 0 && l < nP)
                    {
                        x += s->c * s->w[d] * y[l * KT + k];
                        xs = x + y[l * KT + k];
                    }
                    s->X[d * K + k0 + k] = x;
                    s->Xs[d * K + k0 + k] = xs;
                }
            }
        }
}

static void sweep_block(int b, void *ctx)
{
    const sweep_args *s = (const sweep_args *)ctx;
    const int r0 = s->a + b * s->rows;
    const int r1 = r0 + s->rows < s->e ? r0 + s->rows : s->e;
    sweep_rows(s, r0, r1, s->scratch + (size_t)b * SCRATCH(s->nk, s->nP));
}

/* One sweep over the n_lev levels [lev[i], lev[i + 1]) on nthr workers.
 * Returns -1 if the scratch allocation failed. */
MCEQ_EXPORT int imex_sweep_f64(int n_lev, const int *lev, int nk, int K, int nD,
                               int nP, const int64_t *m_ptr, const int *m_col,
                               const double *va, const double *vd,
                               const int64_t *b_ptr, const int *b_col,
                               const double *vb, const double *mix,
                               const double *tp, const double *kinv,
                               const int *slot, const double *den,
                               const double *w, double c, double ri,
                               const double *rhs, double *X, double *Xs,
                               int nthr)
{
    const int max_blk = 4 * (nthr > 1 ? nthr : 1);
    double *scratch = (double *)malloc(sizeof(double) * max_blk * SCRATCH(nk, nP));
    if (!scratch)
        return -1;
    sweep_args s = {0,     0,     0,     nk,    K,   nD,  nP,   m_ptr,
                    b_ptr, m_col, b_col, slot,  va,  vd,  vb,   mix,
                    tp,    kinv,  den,   w,     rhs, c,   ri,   X,
                    Xs,    scratch};
    for (int i = 0; i < n_lev; ++i)
    {
        s.a = lev[i];
        s.e = lev[i + 1];
        const int n = s.e - s.a;
        /* serial below 64 states: the fork costs more than the rows */
        const int nw = n < 64 ? 1 : nthr;
        const int nblk = n < 4 * nw ? (n < nw ? n : nw) : 4 * nw;
        s.rows = (n + nblk - 1) / nblk;
        for_blocks((n + s.rows - 1) / s.rows, nw, sweep_block, &s);
    }
    free(scratch);
    return 0;
}
