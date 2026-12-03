/* Row blocks of a kernel over at most `nthr` workers.
 *
 * macOS: a GCD apply whose workers take the blocks dynamically. Elsewhere:
 * an OpenMP team of always `nthr` threads, of which the first `nw` take
 * contiguous runs of blocks: every call gives a worker the same rows, so the
 * operator slice it reads stays in that core's cache, and the team never
 * changes size (a smaller team makes libgomp end the surplus threads and
 * start new ones on the next call). Serial without either, or at nw <= 1.
 *
 * `nw` is the smaller of nthr, nblk and `work` / WORK_PER_WORKER: small
 * products run on fewer workers, whose synchronisation would cost more than
 * their share of the work.
 *
 * This code is part of MCEq https://github.com/mceq-project/MCEq licensed
 * under the BSD 3-clause.
 */

#ifndef MCEQ_BLOCKS_H
#define MCEQ_BLOCKS_H

#include <stdint.h>

#if defined(_MSC_VER) && _MSC_VER >= 1200
#define MCEQ_EXPORT __declspec(dllexport)
#else
#define MCEQ_EXPORT
#endif

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <stdatomic.h>
#elif defined(_OPENMP)
#include <omp.h>
#endif

/* Multiply-adds (nonzeros x columns, or elements) per worker below which a
 * kernel uses fewer workers. */
#ifndef WORK_PER_WORKER
#define WORK_PER_WORKER (1 << 16)
#endif

typedef void (*block_fn)(int b, void *ctx);

static void for_blocks(int nblk, int nthr, double work, block_fn fn, void *ctx)
{
    int nw = nthr < nblk ? nthr : nblk;
    const double by_work = work / WORK_PER_WORKER;
    if (by_work < nw)
        nw = by_work > 1 ? (int)by_work : 1;
    if (nw > 1)
    {
#if defined(__APPLE__)
        __block atomic_int next = 0;
        dispatch_apply((size_t)nw,
                       dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t w) {
                         (void)w;
                         int b;
                         while ((b = atomic_fetch_add_explicit(
                                     &next, 1, memory_order_relaxed)) < nblk)
                             fn(b, ctx);
                       });
        return;
#elif defined(_OPENMP)
#pragma omp parallel num_threads(nthr)
        {
            const int t = omp_get_thread_num();
            if (t < nw)
                for (int b = (int)((int64_t)nblk * t / nw);
                     b < (int)((int64_t)nblk * (t + 1) / nw); ++b)
                    fn(b, ctx);
        }
        return;
#endif
    }
    for (int b = 0; b < nblk; ++b)
        fn(b, ctx);
}

#endif
