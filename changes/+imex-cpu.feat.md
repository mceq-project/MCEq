The IMEX integrator runs threaded on the host: its operator products use the
CSR kernel of the ETD2 extension and its level-sweep preconditioner a compiled
kernel (``imex_sweep_f64``) on ``config.threads`` workers.
