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

#pragma STDC FP_CONTRACT OFF

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>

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

int etd2_diag_factors(int dim, int K, int per_lane, double phi1_small,
                      double phi2_small, const double *h, const double *ri,
                      const double *d_int, const double *d_dec, double *eD,
                      double *phi1, double *phi2, int nthr)
{
    const int rows = 1 + 16384 / (K > 0 ? K : 1);
    const int nblk = (dim + rows - 1) / rows;
    if (nthr <= 1 || nblk <= 1)
    {
        factor_rows(0, dim, K, per_lane, phi1_small, phi2_small, h, ri, d_int,
                    d_dec, eD, phi1, phi2);
        return 0;
    }
    __block atomic_int next = 0;
    dispatch_apply((size_t)(nthr < nblk ? nthr : nblk),
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t w) {
                     (void)w;
                     int b;
                     while ((b = atomic_fetch_add_explicit(
                                 &next, 1, memory_order_relaxed)) < nblk)
                     {
                         const int r0 = b * rows;
                         const int r1 = r0 + rows < dim ? r0 + rows : dim;
                         factor_rows(r0, r1, K, per_lane, phi1_small, phi2_small,
                                     h, ri, d_int, d_dec, eD, phi1, phi2);
                     }
                   });
    return 0;
}
