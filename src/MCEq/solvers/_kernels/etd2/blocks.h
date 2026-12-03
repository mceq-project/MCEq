/* Row blocks of a kernel over `nthr` workers.
 *
 * macOS: a GCD apply whose workers take the blocks dynamically. Elsewhere:
 * an OpenMP loop with a static schedule, so every call gives a worker the
 * same rows and the operator slice it reads stays in that core's cache.
 * Serial without either, or at nthr <= 1.
 *
 * This code is part of MCEq https://github.com/mceq-project/MCEq licensed
 * under the BSD 3-clause.
 */

#ifndef MCEQ_BLOCKS_H
#define MCEQ_BLOCKS_H

#if defined(_MSC_VER) && _MSC_VER >= 1200
#define MCEQ_EXPORT __declspec(dllexport)
#else
#define MCEQ_EXPORT
#endif

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <stdatomic.h>
#endif

typedef void (*block_fn)(int b, void *ctx);

static void for_blocks(int nblk, int nthr, block_fn fn, void *ctx)
{
    const int nw = nthr < nblk ? nthr : nblk;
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
        int b;
#pragma omp parallel for schedule(static) num_threads(nw)
        for (b = 0; b < nblk; ++b)
            fn(b, ctx);
        return;
#endif
    }
    for (int b = 0; b < nblk; ++b)
        fn(b, ctx);
}

#endif
