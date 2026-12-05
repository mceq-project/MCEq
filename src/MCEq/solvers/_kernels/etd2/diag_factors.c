/* The diagonal factors of one ETD2 step (docs/solver_math.rst, stage 1),
 * threaded:
 *
 *     z = h (d_int + ri d_dec)
 *     eD = e^z    hphi1 = h phi1(z)    hphi2 = h phi2(z)
 *     phi1(z) = (e^z - 1) / z    phi2(z) = (e^z - 1 - z) / z^2
 *
 * on rows of K lanes: lane k has its own step h[k] and inverse density
 * ri[k]; the diagonals are (dim,) (one value per row) or (dim, K) with
 * `per_lane`. Below phi1_small and phi2_small in |z| the phi are their
 * Taylor series. The arithmetic follows
 * MCEq.solvers.numerics.diagonal_factors and phi_factors operation by
 * operation, without contraction, so it rounds like the numpy lowering up to
 * the last bit of exp.
 *
 * This code is part of MCEq https://github.com/mceq-project/MCEq licensed
 * under the BSD 3-clause.
 */

#include <math.h>
#include <stddef.h>

#include "blocks.h"

/* Elements per work block. */
#define BLOCK_ELEMS 2048

static void factor_rows(int r0, int r1, int K, int per_lane, double phi1_small,
                        double phi2_small, const double *h, const double *ri,
                        const double *d_int, const double *d_dec, double *eD,
                        double *hphi1, double *hphi2)
{
    for (int i = r0; i < r1; ++i)
        for (int k = 0; k < K; ++k)
        {
            const size_t j = (size_t)i * (size_t)K + (size_t)k;
            const size_t d = per_lane ? j : (size_t)i;
            const double z = (d_dec[d] * ri[k] + d_int[d]) * h[k];
            const double e = exp(z);
            const double em1 = e - 1.0;
            const double az = fabs(z);
            /* phi1 = (e^z - 1)/z, series 1 + z/2 + z^2/6 */
            const double phi1 = az > phi1_small
                                    ? em1 / z
                                    : (z * (1.0 / 6.0) + 0.5) * z + 1.0;
            /* phi2 = (e^z - 1 - z)/z^2, series 1/2 + z/6 + z^2/24 + z^3/120 */
            const double phi2 =
                az > phi2_small
                    ? (em1 - z) / (z * z)
                    : ((z * (1.0 / 120.0) + 1.0 / 24.0) * z + 1.0 / 6.0) * z + 0.5;
            eD[j] = e;
            hphi1[j] = phi1 * h[k];
            hphi2[j] = phi2 * h[k];
        }
}

typedef struct
{
    int dim, K, per_lane, rows;
    double phi1_small, phi2_small;
    const double *h, *ri, *d_int, *d_dec;
    double *eD, *hphi1, *hphi2;
} factor_args;

static void factor_block(int b, void *ctx)
{
    const factor_args *a = (const factor_args *)ctx;
    const int r0 = b * a->rows;
    const int r1 = r0 + a->rows < a->dim ? r0 + a->rows : a->dim;
    factor_rows(r0, r1, a->K, a->per_lane, a->phi1_small, a->phi2_small, a->h,
                a->ri, a->d_int, a->d_dec, a->eD, a->hphi1, a->hphi2);
}

MCEQ_EXPORT int etd2_diag_factors(int dim, int K, int per_lane, double phi1_small,
                                  double phi2_small, const double *h,
                                  const double *ri, const double *d_int,
                                  const double *d_dec, double *eD, double *hphi1,
                                  double *hphi2, int nthr)
{
    const int rows = 1 + BLOCK_ELEMS / (K > 0 ? K : 1);
    factor_args a = {dim,   K,     per_lane, rows, phi1_small, phi2_small, h,
                     ri,    d_int, d_dec,    eD,   hphi1,      hphi2};
    /* exp, expm1 and the phi quotients: about 32 multiply-adds per element */
    for_blocks((dim + rows - 1) / rows, nthr, 32.0 * dim * K, factor_block, &a);
    return 0;
}
