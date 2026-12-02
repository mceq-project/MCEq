One host backend: `cpu_etd2`, MCEq's compiled kernels, which `"auto"` selects;
CUDA stays opt-in. The MKL, Accelerate and scipy (`numpy_etd2`) backends are
removed, and `kernel_config` values `"numpy"`, `"mkl"` and `"accelerate"`
select `cpu_etd2`. `config.threads` / `config.set_threads(n)` replace
`mkl_threads` / `set_mkl_threads` (kept as an alias).
