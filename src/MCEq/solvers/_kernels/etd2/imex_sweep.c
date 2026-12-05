/* The IMEX level sweep (MCEq.solvers.imex.LevelSweep): one forward sweep of
 * the lower part of (I - c J) X = rhs, c = gamma h, the GMRES preconditioner
 * of the IMEX step (docs/solver_math.rst, "Preconditioner", imex-sweep).
 *
 * States are in level order, arrays (N, nk, K) row-major, entry values
 * (nnz, nk). Xs = S X is the sec(theta)-coupled solution that the entries of
 * later levels read. With d = d_int + ri d_dec, den = 1 - c d and w = d / den
 * (from LevelSweep.prepare), for a state r and mode l:
 *
 *     p = sum_e (va_e + ri vd_e) Xs[col_e]      (mixed group)
 *     q = sum_e vb_e Xs[col_e]                  (loss band)
 *     z = (rhs + c (mix p + q)) / den           (mix on the leading nD modes)
 *
 * Outside the corner X = Xs = z. A state of the sec(theta) corner (slot >= 0)
 * solves its block K = I - c T_P diag(w) on the leading nP modes:
 *
 *     u = T_P z,   y = Kinv u (= T_P X),   X = z + c w y,   Xs = X + y.
 *
 * The entry values are fp32 (the sweep is the preconditioner; halving their
 * bytes halves the memory traffic that bounds it), sums and states fp64.
 *
 * Per level two passes on the workers: the sums p, q over (state, chunk of
 * modes; the modes are split only as far as small levels need it to keep 4
 * items per worker), then z and the corner per state. Every value has one
 * writer and a fixed summation order, so the result does not depend on the
 * threads.
 *
 * This code is part of MCEq https://github.com/mceq-project/MCEq licensed
 * under the BSD 3-clause.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "blocks.h"

/* Fewest modes per work item of the gather pass. */
#define MIN_MODES 8

typedef struct
{
    /* the current level: first state a, n states, nch chunks of mch modes
     * (gather pass), rows states per block (finish pass) */
    int a, n, nch, mch, rows;
    int nk, K, nD, nP;
    const int64_t *m_ptr, *b_ptr;
    const int *m_col, *b_col, *slot;
    const float *va, *vd, *vb;
    const double *mix, *tp, *kinv, *den, *w, *rhs;
    double c, ri;
    double *X, *Xs, *P, *Q, *scratch;
} sweep_args;

/* p and q of the modes of one chunk of one state. */
static void gather_item(int b, void *ctx)
{
    const sweep_args *s = (const sweep_args *)ctx;
    const int nk = s->nk, K = s->K, i = b / s->nch, r = s->a + i;
    const int l0 = (b % s->nch) * s->mch, l1 = l0 + s->mch < nk ? l0 + s->mch : nk;
    double *p = s->P + (size_t)i * nk * K, *q = s->Q + (size_t)i * nk * K;
    for (size_t j = (size_t)l0 * K; j < (size_t)l1 * K; ++j)
        p[j] = q[j] = 0.0;
    const double ri = s->ri;
    for (int64_t e = s->m_ptr[r]; e < s->m_ptr[r + 1]; ++e)
    {
        const double *x = s->Xs + (size_t)s->m_col[e] * nk * K;
        const float *va = s->va + e * nk, *vd = s->vd + e * nk;
        if (K == 1) /* contiguous over the modes */
            for (int l = l0; l < l1; ++l)
                p[l] += (va[l] + ri * vd[l]) * x[l];
        else
            for (int l = l0; l < l1; ++l)
            {
                const double v = va[l] + ri * vd[l];
                for (int k = 0; k < K; ++k)
                    p[l * K + k] += v * x[l * K + k];
            }
    }
    for (int64_t e = s->b_ptr[r]; e < s->b_ptr[r + 1]; ++e)
    {
        const double *x = s->Xs + (size_t)s->b_col[e] * nk * K;
        const float *vb = s->vb + e * nk;
        if (K == 1)
            for (int l = l0; l < l1; ++l)
                q[l] += vb[l] * x[l];
        else
            for (int l = l0; l < l1; ++l)
                for (int k = 0; k < K; ++k)
                    q[l * K + k] += vb[l] * x[l * K + k];
    }
}

/* The corner block of state r (slot sl): x holds z on entry and X on exit,
 * xs gets Xs; u, y are (nP, K) scratch. */
static void corner_solve(const sweep_args *s, int r, int sl, double *x, double *xs,
                         double *u, double *y)
{
    const int nk = s->nk, K = s->K, nP = s->nP;
    const double *kinv = s->kinv + (size_t)sl * nP * nP;
    for (int m = 0; m < nP; ++m) /* u = T_P z */
        for (int k = 0; k < K; ++k)
        {
            double v = 0.0;
            for (int l = 0; l < nk; ++l)
                v += s->tp[m * nk + l] * x[l * K + k];
            u[m * K + k] = v;
        }
    for (int m = 0; m < nP; ++m) /* y = Kinv u */
        for (int k = 0; k < K; ++k)
        {
            double v = 0.0;
            for (int j = 0; j < nP; ++j)
                v += kinv[m * nP + j] * u[j * K + k];
            y[m * K + k] = v;
        }
    for (int l = 0; l < nP; ++l) /* X = z + c w y, Xs = X + y */
        for (int k = 0; k < K; ++k)
        {
            const int j = l * K + k;
            x[j] += s->c * s->w[(size_t)r * nk + l] * y[j];
            xs[j] = x[j] + y[j];
        }
}

/* z, then the corner block, of the states of one block. */
static void finish_block(int b, void *ctx)
{
    const sweep_args *s = (const sweep_args *)ctx;
    const int nk = s->nk, K = s->K, nD = s->nD, nP = s->nP;
    double *u = s->scratch + (size_t)b * 2 * nP * K, *y = u + (size_t)nP * K;
    for (int i = b * s->rows; i < (b + 1) * s->rows && i < s->n; ++i)
    {
        const int r = s->a + i;
        const size_t o = (size_t)r * nk * K;
        const double *p = s->P + (size_t)i * nk * K, *q = s->Q + (size_t)i * nk * K;
        double *x = s->X + o, *xs = s->Xs + o;
        for (int l = 0; l < nk; ++l) /* z = (rhs + c (mix p + q)) / den */
            for (int k = 0; k < K; ++k)
            {
                double pm = p[l * K + k];
                if (l < nD)
                {
                    pm = 0.0;
                    for (int j = 0; j < nD; ++j)
                        pm += s->mix[l * nD + j] * p[j * K + k];
                }
                const int j = l * K + k;
                x[j] = (s->rhs[o + j] + s->c * (pm + q[j])) /
                       s->den[(size_t)r * nk + l];
                xs[j] = x[j];
            }
        if (s->slot[r] >= 0)
            corner_solve(s, r, s->slot[r], x, xs, u, y);
    }
}

/* One sweep over the n_lev levels [lev[i], lev[i + 1]) on nthr workers.
 * Returns -1 if the scratch allocation failed. */
MCEQ_EXPORT int imex_sweep_f64(int n_lev, const int *lev, int nk, int K, int nD,
                               int nP, const int64_t *m_ptr, const int *m_col,
                               const float *va, const float *vd,
                               const int64_t *b_ptr, const int *b_col,
                               const float *vb, const double *mix,
                               const double *tp, const double *kinv,
                               const int *slot, const double *den,
                               const double *w, double c, double ri,
                               const double *rhs, double *X, double *Xs,
                               int nthr)
{
    /* 4 work items per worker balance levels of uneven states */
    const int nw = nthr > 1 ? nthr : 1, max_blk = 4 * nw;
    int widest = 1;
    for (int i = 0; i < n_lev; ++i)
        if (lev[i + 1] - lev[i] > widest)
            widest = lev[i + 1] - lev[i];
    /* p and q of the widest level, then u, y of every finish block */
    const size_t level = (size_t)widest * nk * K;
    double *buf = (double *)malloc(
        sizeof(double) * (2 * level + (size_t)max_blk * 2 * (nP > 0 ? nP : 1) * K));
    if (!buf)
        return -1;
    sweep_args s = {.nk = nk,
                    .K = K,
                    .nD = nD,
                    .nP = nP,
                    .m_ptr = m_ptr,
                    .b_ptr = b_ptr,
                    .m_col = m_col,
                    .b_col = b_col,
                    .slot = slot,
                    .va = va,
                    .vd = vd,
                    .vb = vb,
                    .mix = mix,
                    .tp = tp,
                    .kinv = kinv,
                    .den = den,
                    .w = w,
                    .rhs = rhs,
                    .c = c,
                    .ri = ri,
                    .X = X,
                    .Xs = Xs,
                    .P = buf,
                    .Q = buf + level,
                    .scratch = buf + 2 * level};
    const int most = (nk + MIN_MODES - 1) / MIN_MODES;
    for (int i = 0; i < n_lev; ++i)
    {
        const int n = lev[i + 1] - lev[i];
        int chunks = nw > 1 ? (max_blk + n - 1) / n : 1;
        chunks = chunks < most ? chunks : most;
        s.a = lev[i];
        s.n = n;
        s.mch = (nk + chunks - 1) / chunks;
        s.nch = (nk + s.mch - 1) / s.mch;
        for_blocks(n * s.nch, nw, (double)nw * WORK_PER_WORKER, gather_item, &s);
        const int nblk = n < max_blk ? n : max_blk;
        s.rows = (n + nblk - 1) / nblk;
        for_blocks((n + s.rows - 1) / s.rows, nw, (double)nw * WORK_PER_WORKER,
                   finish_block, &s);
    }
    free(buf);
    return 0;
}
