/* The off-diagonal product of the ETD2 step on the row-major (dim, K) state:
 *
 *     out[i, k] = acc out[i, k] + sum_j A[i, j] x[j, k]
 *                               + ri[k] sum_j B[i, j] x[j, k]
 *
 * with acc 0 or 1 and A, B in CSR (int64 row pointers, int32 column
 * indices). Both matrices are read in one pass over the rows, so the decay
 * part needs no buffer.
 * The columns are processed in chunks of 8, 4, 2 and 1 with the accumulators
 * in registers, U nonzeros at a time into separate partial sums so that each
 * row has about four independent FMA chains; the row blocks `blk` are taken dynamically by `nthr` workers
 * of a GCD apply (serial at nthr <= 1).
 *
 * This code is part of MCEq https://github.com/mceq-project/MCEq licensed
 * under the BSD 3-clause.
 */

#include <dispatch/dispatch.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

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

/* K = 1: four partial sums per row break the dependency chain of the FMAs. */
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
            single_##SUF(r0, r1, ap, ai, ax, bp, bi, bx, ri[0], acc, x, out);           \
            return;                                                                \
        }                                                                          \
        int c = 0;                                                                 \
        for (; c + 8 <= K; c += 8)                                                 \
            chunk8_##SUF(r0, r1, K, c, ap, ai, ax, bp, bi, bx, ri, ri_step, acc, x, out); \
        if (c + 4 <= K)                                                            \
        {                                                                          \
            chunk4_##SUF(r0, r1, K, c, ap, ai, ax, bp, bi, bx, ri, ri_step, acc, x, out); \
            c += 4;                                                                \
        }                                                                          \
        if (c + 2 <= K)                                                            \
        {                                                                          \
            chunk2_##SUF(r0, r1, K, c, ap, ai, ax, bp, bi, bx, ri, ri_step, acc, x, out); \
            c += 2;                                                                \
        }                                                                          \
        if (c < K)                                                                 \
            chunk1_##SUF(r0, r1, K, c, ap, ai, ax, bp, bi, bx, ri, ri_step, acc, x, out); \
    }                                                                              \
                                                                                   \
    int csr_apply_off_##SUF(int nblk, const int *blk, int K, const int64_t *ap,    \
                            const int32_t *ai, const T *ax, const int64_t *bp,     \
                            const int32_t *bi, const T *bx, const T *ri,           \
                            int ri_step, int acc, const T *x, T *out, int nthr)    \
    {                                                                              \
        if (nthr <= 1 || nblk <= 1)                                                \
        {                                                                          \
            for (int b = 0; b < nblk; ++b)                                         \
                rows_##SUF(blk[b], blk[b + 1], K, ap, ai, ax, bp, bi, bx, ri,      \
                           ri_step, acc, x, out);                                       \
            return 0;                                                              \
        }                                                                          \
        __block atomic_int next = 0;                                               \
        dispatch_apply((size_t)(nthr < nblk ? nthr : nblk),                        \
                       dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),   \
                       ^(size_t w) {                                               \
                         (void)w;                                                  \
                         int b;                                                    \
                         while ((b = atomic_fetch_add_explicit(                    \
                                     &next, 1, memory_order_relaxed)) < nblk)      \
                             rows_##SUF(blk[b], blk[b + 1], K, ap, ai, ax, bp, bi, \
                                        bx, ri, ri_step, acc, x, out);                  \
                       });                                                         \
        return 0;                                                                  \
    }

/* 128-bit vectors: 2 doubles or 4 floats */
APPLY_OFF(f64, double, 1, 2)
APPLY_OFF(f32, float, 2, 4)
