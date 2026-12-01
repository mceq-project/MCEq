Speed up the Accelerate backend: both off-diagonal products, the Legendre
loss band and the diagonal factors run in multithreaded C kernels of the
``spacc`` extension; ``solve_batch`` defaults to ``carousel_K = min(K // 2, 16)``
there. Build integration paths with a scalar piecewise-polynomial 1/rho and
vectorized step means, and evaluate the CORSIKA density profile in one C call.
