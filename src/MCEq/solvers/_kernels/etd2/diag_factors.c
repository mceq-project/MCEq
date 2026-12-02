/* The diagonal factors of one ETD2 step, threaded:
 *
 *     z = h (d_int + ri d_dec)
 *     eD = e^z    hphi1 = h phi1(z)    hphi2 = h phi2(z)
 *
 * on rows of K lanes: h and ri are (K,) lane rows, the diagonals (dim,)
 * (one value per row) or (dim, K) with `per_lane`. The arithmetic follows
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

static void factor_rows(int r0, int r1, int K, int per_lane, double phi1_small,
                        double phi2_small, const double *h, const double *ri,
                        const double *d_int, const double *d_dec, double *eD,
                        double *phi1, double *phi2)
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
            const double p1 = az > phi1_small ? em1 / z
                                              : (z * (1.0 / 6.0) + 0.5) * z + 1.0;
            const double p2 =
                az > phi2_small
                    ? (em1 - z) / (z * z)
                    : ((z * (1.0 / 120.0) + 1.0 / 24.0) * z + 1.0 / 6.0) * z + 0.5;
            eD[j] = e;
            phi1[j] = p1 * h[k];
            phi2[j] = p2 * h[k];
        }
}

typedef struct
{
    int dim, K, per_lane, rows;
    double phi1_small, phi2_small;
    const double *h, *ri, *d_int, *d_dec;
    double *eD, *phi1, *phi2;
} factor_args;

static void factor_block(int b, void *ctx)
{
    const factor_args *a = (const factor_args *)ctx;
    const int r0 = b * a->rows;
    const int r1 = r0 + a->rows < a->dim ? r0 + a->rows : a->dim;
    factor_rows(r0, r1, a->K, a->per_lane, a->phi1_small, a->phi2_small, a->h,
                a->ri, a->d_int, a->d_dec, a->eD, a->phi1, a->phi2);
}

MCEQ_EXPORT int etd2_diag_factors(int dim, int K, int per_lane, double phi1_small,
                                  double phi2_small, const double *h,
                                  const double *ri, const double *d_int,
                                  const double *d_dec, double *eD, double *phi1,
                                  double *phi2, int nthr)
{
    /* blocks of about 2048 elements */
    const int rows = 1 + 2048 / (K > 0 ? K : 1);
    factor_args a = {dim,   K,     per_lane, rows, phi1_small, phi2_small, h,
                     ri,    d_int, d_dec,    eD,   phi1,       phi2};
    for_blocks((dim + rows - 1) / rows, nthr, factor_block, &a);
    return 0;
}
