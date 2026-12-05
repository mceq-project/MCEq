/* The off-diagonal product F = N x of the ETD2 step (docs/solver_math.rst,
 * stages 2 and 4) on the row-major (dim, K) state:
 *
 *     out[i, k] = acc out[i, k] + sum_j A[i, j] x[j, k]
 *                               + ri[k] sum_j B[i, j] x[j, k]
 *
 * with A = int_off, B = dec_off and acc 0 or 1; (ap, ai, ax) and (bp, bi, bx)
 * are their CSR triples. A and B are block diagonal over n_k angular modes of
 * n_state states (dim = n_k n_state; n_k = 1 on 1D runs) with one CSR pattern
 * per matrix for all blocks (int64 row pointers, int32 column indices over the
 * n_state states) and the values of mode l at ax + l a_stride: the indices
 * are read once for all modes. Both matrices are read in one pass over the
 * rows, so the decay part needs no buffer.
 *
 * The columns are processed in chunks of 8, 4, 2 and 1 with the accumulators
 * in registers, U nonzeros at a time into separate partial sums so that each
 * row has about four independent FMA chains. The work items are (group of
 * modes, block `blk` of states) on `nthr` workers (blocks.h): a group spans
 * as many modes as keep their slices of x within GROUP_BYTES (L2), so the
 * gathers stay in cache while the indices of a block serve every mode of
 * the group. One macro template over the state type T (f64, f32) and the
 * column width W, instantiated at the bottom.
 *
 * This code is part of MCEq https://github.com/mceq-project/MCEq licensed
 * under the BSD 3-clause.
 */

#include <stddef.h>
#include <stdint.h>

#include "blocks.h"

/* L2 budget: bytes of x that one group of modes may span. */
#define GROUP_BYTES (256 * 1024)

#define CHUNK(SUF, T, W, U)                                                       \
    static void chunk##W##_##SUF(int r0, int r1, int K, int c0,                    \
                                 const int64_t *ap, const int32_t *ai,             \
                                 const T *ax, const int64_t *bp,                   \
                                 const int32_t *bi, const T *bx, const T *ri,      \
                                 int ri_step, int acc, const T *restrict x,        \
                                 T *restrict out)                                  \
    {                                                                              \
        T r[W];                                                                    \
        for (int k = 0; k < W; ++k)                                                \
            r[k] = ri[(c0 + k) * ri_step];                                         \
        for (int i = r0; i < r1; ++i)                                              \
        {                                                                          \
            T s[U][W] = {{0}}, t[U][W] = {{0}};                                    \
            int64_t p = ap[i];                                                     \
            for (; p + U <= ap[i + 1]; p += U)                                     \
                for (int u = 0; u < U; ++u)                                        \
                {                                                                  \
                    const T v = ax[p + u];                                         \
                    const T *xr = x + (size_t)ai[p + u] * K + c0;                  \
                    for (int k = 0; k < W; ++k)                                    \
                        s[u][k] += v * xr[k];                                      \
                }                                                                  \
            for (; p < ap[i + 1]; ++p)                                             \
            {                                                                      \
                const T v = ax[p];                                                 \
                const T *xr = x + (size_t)ai[p] * K + c0;                          \
                for (int k = 0; k < W; ++k)                                        \
                    s[0][k] += v * xr[k];                                          \
            }                                                                      \
            for (p = bp[i]; p + U <= bp[i + 1]; p += U)                            \
                for (int u = 0; u < U; ++u)                                        \
                {                                                                  \
                    const T v = bx[p + u];                                         \
                    const T *xr = x + (size_t)bi[p + u] * K + c0;                  \
                    for (int k = 0; k < W; ++k)                                    \
                        t[u][k] += v * xr[k];                                      \
                }                                                                  \
            for (; p < bp[i + 1]; ++p)                                             \
            {                                                                      \
                const T v = bx[p];                                                 \
                const T *xr = x + (size_t)bi[p] * K + c0;                          \
                for (int k = 0; k < W; ++k)                                        \
                    t[0][k] += v * xr[k];                                          \
            }                                                                      \
            for (int u = 1; u < U; ++u)                                            \
                for (int k = 0; k < W; ++k)                                        \
                {                                                                  \
                    s[0][k] += s[u][k];                                            \
                    t[0][k] += t[u][k];                                            \
                }                                                                  \
            T *o = out + (size_t)i * K + c0;                                       \
            for (int k = 0; k < W; ++k)                                            \
                o[k] = (acc ? o[k] : 0) + (s[0][k] + r[k] * t[0][k]);              \
        }                                                                          \
    }

/* K = 1: scalar accumulators and ri read once, four partial sums per row to
 * break the FMA dependency chain; measured faster than chunk1 at K = 1. */
#define SINGLE(SUF, T)                                                            \
    static void single_##SUF(int r0, int r1, const int64_t *ap,                    \
                             const int32_t *ai, const T *ax, const int64_t *bp,    \
                             const int32_t *bi, const T *bx, T ri, int acc,        \
                             const T *restrict x, T *restrict out)                 \
    {                                                                              \
        for (int i = r0; i < r1; ++i)                                              \
        {                                                                          \
            T s0 = 0, s1 = 0, s2 = 0, s3 = 0, t0 = 0, t1 = 0;                      \
            int64_t p = ap[i];                                                     \
            const int64_t e = ap[i + 1];                                           \
            for (; p + 4 <= e; p += 4)                                             \
            {                                                                      \
                s0 += ax[p] * x[ai[p]];                                            \
                s1 += ax[p + 1] * x[ai[p + 1]];                                    \
                s2 += ax[p + 2] * x[ai[p + 2]];                                    \
                s3 += ax[p + 3] * x[ai[p + 3]];                                    \
            }                                                                      \
            for (; p < e; ++p)                                                     \
                s0 += ax[p] * x[ai[p]];                                            \
            p = bp[i];                                                             \
            const int64_t f = bp[i + 1];                                           \
            for (; p + 2 <= f; p += 2)                                             \
            {                                                                      \
                t0 += bx[p] * x[bi[p]];                                            \
                t1 += bx[p + 1] * x[bi[p + 1]];                                    \
            }                                                                      \
            for (; p < f; ++p)                                                     \
                t0 += bx[p] * x[bi[p]];                                            \
            out[i] = (acc ? out[i] : 0) + (((s0 + s1) + (s2 + s3)) + ri * (t0 + t1)); \
        }                                                                          \
    }

/* The arguments of every column chunk in rows_##SUF. */
#define CHUNK_ARGS r0, r1, K, c, ap, ai, ax, bp, bi, bx, ri, ri_step, acc, x, out

#define APPLY_OFF(SUF, T, U8, U4)                                                 \
    CHUNK(SUF, T, 8, U8)                                                           \
    CHUNK(SUF, T, 4, U4)                                                           \
    CHUNK(SUF, T, 2, 4)                                                            \
    CHUNK(SUF, T, 1, 4)                                                            \
    SINGLE(SUF, T)                                                                 \
                                                                                   \
    static void rows_##SUF(int r0, int r1, int K, const int64_t *ap,               \
                           const int32_t *ai, const T *ax, const int64_t *bp,      \
                           const int32_t *bi, const T *bx, const T *ri,            \
                           int ri_step, int acc, const T *x, T *out)               \
    {                                                                              \
        if (K == 1)                                                                \
        {                                                                          \
            single_##SUF(r0, r1, ap, ai, ax, bp, bi, bx, ri[0], acc, x, out);      \
            return;                                                                \
        }                                                                          \
        int c = 0;                                                                 \
        for (; c + 8 <= K; c += 8)                                                 \
            chunk8_##SUF(CHUNK_ARGS);                                              \
        if (c + 4 <= K)                                                            \
        {                                                                          \
            chunk4_##SUF(CHUNK_ARGS);                                              \
            c += 4;                                                                \
        }                                                                          \
        if (c + 2 <= K)                                                            \
        {                                                                          \
            chunk2_##SUF(CHUNK_ARGS);                                              \
            c += 2;                                                                \
        }                                                                          \
        if (c < K)                                                                 \
            chunk1_##SUF(CHUNK_ARGS);                                              \
    }                                                                              \
                                                                                   \
    typedef struct                                                                 \
    {                                                                              \
        const int *blk;                                                            \
        int nblk, K, ri_step, acc, n_k, n_state, G;                                \
        int64_t a_stride, b_stride;                                                \
        const int64_t *ap, *bp;                                                    \
        const int32_t *ai, *bi;                                                    \
        const T *ax, *bx, *ri, *x;                                                 \
        T *out;                                                                    \
    } args_##SUF;                                                                  \
                                                                                   \
    static void block_##SUF(int b, void *ctx)                                      \
    {                                                                              \
        const args_##SUF *a = (const args_##SUF *)ctx;                             \
        const int l0 = (b / a->nblk) * a->G;                                       \
        const int l1 = l0 + a->G < a->n_k ? l0 + a->G : a->n_k;                    \
        b %= a->nblk;                                                              \
        for (int l = l0; l < l1; ++l)                                              \
        {                                                                          \
            const size_t m = (size_t)l * a->n_state * a->K;                        \
            rows_##SUF(a->blk[b], a->blk[b + 1], a->K, a->ap, a->ai,               \
                       a->ax + l * a->a_stride, a->bp, a->bi,                      \
                       a->bx + l * a->b_stride, a->ri, a->ri_step, a->acc,         \
                       a->x + m, a->out + m);                                      \
        }                                                                          \
    }                                                                              \
                                                                                   \
    MCEQ_EXPORT int csr_apply_off_##SUF(                                           \
        int nblk, const int *blk, int K, int n_k, int n_state, const int64_t *ap,  \
        const int32_t *ai, const T *ax, int64_t a_stride, const int64_t *bp,       \
        const int32_t *bi, const T *bx, int64_t b_stride, const T *ri,             \
        int ri_step, int acc, const T *x, T *out, int nthr)                        \
    {                                                                              \
        const size_t slice = (size_t)n_state * K * sizeof(T);                      \
        int G = slice < GROUP_BYTES ? (int)(GROUP_BYTES / slice) : 1;              \
        G = G < n_k ? G : n_k;                                                     \
        args_##SUF a = {blk, nblk, K, ri_step, acc, n_k, n_state, G, a_stride,     \
                        b_stride, ap, bp, ai, bi, ax, bx, ri, x, out};             \
        const double work = (double)(ap[n_state] + bp[n_state] + n_state) * n_k * K; \
        for_blocks(nblk * ((n_k + G - 1) / G), nthr, work, block_##SUF, &a);       \
        return 0;                                                                  \
    }

/* 128-bit vectors: 2 doubles or 4 floats */
APPLY_OFF(f64, double, 1, 2)
APPLY_OFF(f32, float, 2, 4)
