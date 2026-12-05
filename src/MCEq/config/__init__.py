import os
import pathlib
import platform
import sys
import warnings

from MCEq import base_path

from . import detect

#: Debug verbosity; level 0 still permits messages logged at level 0
debug_level = 1
#: Override debug prinput for functions listed here (just give the name,
#: "get_solution" for instance) Warning, this option slows down initialization
#: by a lot. Use only when needed.
override_debug_fcn = []
#: Override debug printout for debug levels < value for the functions above
override_max_level = 10
#: Print module name in debug output
print_module = False

# =================================================================
# Paths and library locations
# =================================================================

#: Directory where the data files for the calculation are stored
data_dir = pathlib.Path(base_path) / "data"

#: File name of the MCEq database
mceq_db_fname = "mceq_base_air_1d_v2.h5"

#: File name of the MCEq database
em_db_fname = "mceq_db_EM_Tsai-Max_Z7.31.h5"

#: Data-release manifest (YAML) listing each database file with its energy
#: grid, checksum and the hadronic models it carries. Additional or updated
#: model files are registered here.
mceq_db_manifest = "mceq_db_manifest_v2.yaml"

#: Refuse a data package on disk whose size or source digest differs from its
#: manifest entry (MCEq.data.download.check_package): a stale copy from an
#: earlier release. Set False to run on a local build under a release name.
verify_data_packages = True

# =================================================================
# Atmosphere and geometry settings
# =================================================================

#: The latest versions of MCEq work in kinetic energy not total energy
#: If you want the result to be compatible with the previous choose
#: 'total energy' else 'kinetic energy'
return_as = "kinetic energy"
#: Atmospheric model in the format: (model, (arguments))
#: CORSIKA BK_USStd is the default — generic, location-free, and dependency-free.
#: NRLMSIS 2.1 (whole-atmosphere refit with newer satellite data) is available
#: opt-in but requires the external 'nrlmsis' package
#: (pip install 'git+https://github.com/afedynitch/nrlmsis2.1').
density_model = ("CORSIKA", ("BK_USStd", None))
#: Alternatives:
#: density_model = ('MSIS21', ('SouthPole', 'January'))   # NRLMSIS 2.1 — needs 'nrlmsis' (opt-in)
#: density_model = ('MSIS00', ('SouthPole', 'January'))  # MSISE-00 (bundled C implementation)
#: density_model = ('MSIS00_IC', ('SouthPole', 'January'))
#: density_model = ('MSIS21_IC', ('SouthPole', 'January'))     # detector-centered NRLMSIS 2.1
#: density_model = ('MSIS21_KM3NeT', ('ORCA', 'January'))      # detector-centered NRLMSIS 2.1 at ORCA
#: density_model = ('GeneralizedTarget', None)

#: Definition of prompt (only for correct accounting). Leptons from parent particles
#: with ctau < prompt_ctau will be counted in the pr_[mu, numu, nue] category, whereas
#: everything else will be attributed to the "conventional" category
# cm (everything shorter-lived than K0s will be considered prompt)
prompt_ctau = 2.6842

#: Bin-averaged rates for databases with stencil-averaged tables: the decay and
#: interaction rates of the parents the database marks become banded stencil
#: operators instead of diagonals, so the counted decays and interactions are bin
#: integrals. No effect on databases without the marks.
bin_average_rates = True

#: Approximate value for the maximum density expected. Used by the
#: atmosphere model. Default value: air at the surface.
max_density = 0.001225
#: Material for interaction lengths, ionization and radiation (=continuous) loss terms
#: Currently available choices: 'air', 'water', 'ice', 'rock', 'co2', 'hydrogen', 'iron'
interaction_medium = "air"

#: Average target mass (for interaction length calculations)
#: Change parameter only in combination with interaction model setting.
#: By default, secondary particle production matrices are calculated for air targets
#: If set to 'auto', use default according to the "interaction_medium" settings below
A_target = "auto"

#: parameters for EarthGeometry
r_E = 6371.315e3  # Earth radius in m, as in CORSIKA
#: Observation level in m. None ends the columns at the ground of the
#: atmosphere's site (its altitude in geometry.atmosphere_parameters.LOCATIONS,
#: e.g. the ice at 2834 m for the South Pole profiles), sea level for models
#: without a site. A level below the ground warns (BelowGroundWarning): the
#: atmosphere is then extrapolated below the surface it describes.
h_obs = None
h_atm = 112.8e3  # top of the atmosphere in m
X_start = 0.0  # starting slant depth in g/cm^-2

#: Default parameters for GeneralizedTarget
#: Total length of the target [m]
len_target = 1000.0
#: density of default material in g/cm^3
env_density = 0.001225
env_name = "air"
# =================================================================
# Parameters of numerical integration
# =================================================================

#: Minimal kinetic energy of the grid (GeV). Above 5 GeV the 1D (collinear)
#: transport is exact to ~1 %; below it the sub-GeV hadrons and muons need the
#: angular path elongation, which a lower ``e_min`` switches on through
#: :data:`secant_1d_table` (1D) or the 2D database. The technical floor is
#: 1e-2 GeV.
e_min = 5.0

#: The maximal energy is 1e12 GeV, but not all interaction models run at such
#: high energies. If you are interested in lower energies, reduce this value
#: for inclusive calculations to max. energy of interest + 4-5 orders of
#: magnitude. For single primaries the maximal energy is directly limited by
#: this value. Smaller grids speed up the initialization and integration.
e_max = 1e11

#: Enable electromagnetic cascade with matrices from the EM database
#: (``em_db_fname``)
enable_em = False

#: ETD2RK kernel implementation. Choices:
#:   "auto"      — the compiled CPU kernels, else MKL; on Windows MKL first,
#:                 else the CPU kernels (CUDA only on request).
#:   "cpu_etd2"  — MCEq's compiled multithreaded CSR kernels (every platform;
#:                 OpenMP threads on Linux, GCD on macOS, one thread on
#:                 Windows).
#:   "mkl_etd2"  — Intel MKL sparse BLAS (needs ``libmkl_rt`` in the
#:                 environment, e.g. ``pip install mkl``).
#:   "cuda_etd2" — the ETD2RK stages as CUDA kernels (requires cupy and a
#:                 CUDA-capable GPU; recommended for large state vectors and
#:                 many solve() calls).
#: "numpy" and "accelerate" also select "cpu_etd2" (docs/porting_to_v2.md).
_kernel_config_request = "auto"

#: Select CUDA device ID if you have multiple GPUs
cuda_gpu_id = 0

#: CUDA floating-point precision of the state (default 64 bits); ``solve()``
#: and the batch routes use it when the call names no ``dtype``.
cuda_fp_precision = 64

#: CUDA precision of the stored off-diagonal operator values: None keeps the
#: state precision; 32 under an fp64 state is mixed precision -- fp32 values,
#: fp64 state and accumulation -- which halves the bytes the sparse product
#: streams per step.
cuda_operator_precision = None

#: Floating point precision (is set automatically)
floatlen = None


def _available_cpus():
    """CPUs this process may run on (the affinity mask, else ``cpu_count``)."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return os.cpu_count() or 1


def _cpu_list(text):
    """CPU ids of a Linux cpulist such as ``"0-7,16"``."""
    ids = set()
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            ids.update(range(int(lo), int(hi or lo) + 1))
    return ids


def _performance_cpus_linux(sysfs="/sys/devices"):
    """Ids of the performance cores: Intel hybrid (``cpu_core`` PMU) or the
    largest ``cpu_capacity`` (ARM big.LITTLE); None if all cores are alike."""
    try:
        with open(f"{sysfs}/cpu_core/cpus") as f:
            return _cpu_list(f.read())
    except (OSError, ValueError):
        pass
    root = f"{sysfs}/system/cpu"
    capacity = {}
    try:
        for name in os.listdir(root):
            if name.startswith("cpu") and name[3:].isdigit():
                with open(f"{root}/{name}/cpu_capacity") as f:
                    capacity[int(name[3:])] = int(f.read())
    except (OSError, ValueError):
        return None
    if len(set(capacity.values())) < 2:
        return None
    top = max(capacity.values())
    return {cpu for cpu, c in capacity.items() if c == top}


def _performance_cores_macos():
    """Logical CPUs of performance level 0 (Apple silicon), else None."""
    import ctypes

    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        n, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
        if libc.sysctlbyname(
            b"hw.perflevel0.logicalcpu", ctypes.byref(n), ctypes.byref(size), None, 0
        ):
            return None
    except (OSError, AttributeError):
        return None
    return n.value or None


def _performance_cores_windows():
    """Logical CPUs of the highest efficiency class (GetSystemCpuSetInformation), else None."""
    import ctypes

    try:
        kernel32 = ctypes.windll.kernel32
        size = ctypes.c_ulong(0)
        kernel32.GetSystemCpuSetInformation(None, 0, ctypes.byref(size), None, 0)
        buf = ctypes.create_string_buffer(size.value)
        if not kernel32.GetSystemCpuSetInformation(
            buf, size, ctypes.byref(size), None, 0
        ):
            return None
    except (OSError, AttributeError):
        return None
    # SYSTEM_CPU_SET_INFORMATION: Size (DWORD), Type (DWORD), ..., EfficiencyClass at byte 18
    classes, off, raw = [], 0, buf.raw[: size.value]
    while off + 19 <= len(raw):
        entry = int.from_bytes(raw[off : off + 4], "little")
        if entry < 19:
            return None
        classes.append(raw[off + 18])
        off += entry
    if len(set(classes)) < 2:
        return None
    return classes.count(max(classes))


def _performance_core_count():
    """CPUs of this process that are performance cores on a hybrid CPU, else
    all of them (``_available_cpus``)."""
    available = _available_cpus()
    if sys.platform == "darwin":
        n = _performance_cores_macos()
    elif sys.platform == "win32":
        n = _performance_cores_windows()
    else:
        fast = _performance_cpus_linux()
        if fast is not None and hasattr(os, "sched_getaffinity"):
            fast &= os.sched_getaffinity(0)
        n = len(fast) if fast else None
    return min(n, available) if n else available


def _default_threads():
    """Solver and BLAS threads to use: an explicit thread count in the environment,
    else ``min(16, cpus)`` over the performance cores this process may run on
    (all its CPUs unless the CPU is hybrid).
    """
    for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        value = os.environ.get(var, "")
        if value.isdigit() and int(value) > 0:
            return int(value)
    return min(16, _performance_core_count())


#: Thread count of the CPU kernels and the BLAS pools: the performance cores of
#: a hybrid CPU (all cores otherwise), at most 16; change with
#: ``MCEq.config.set_threads(n)`` or ``OMP_NUM_THREADS``.
threads = _default_threads()

# =========================================================================
# Advanced settings
# =========================================================================

#: Default parameters of the non-uniform ETD2 integration path
#: (:func:`MCEq.solvers.etd2_nonuniform_path`); each can be overridden per
#: call via ``MCEqRun.solve(..., eps=..., dX_max=...)``.
etd2_path = {
    #: Within-step log inverse-density variation. None selects .03 for
    #: 1D hadronic/lepton transport and .01 for 2D or electron transport.
    #: A numerical-accuracy guideline for the path controller; validate
    #: flux accuracy separately.
    "eps": None,
    #: Requested ceiling in g/cm^2: None selects 5 for 1D hadronic/lepton
    #: transport, 2 for 2D or electron transport. Matrix guards still apply.
    "dX_max": None,
    #: Floor on the step size. Prevents the controller from picking 0
    #: when |d ln rho_inv / dX| is very large (top of atmosphere).
    "dX_min": 0.01,
    #: Forward-FD probe span in g/cm^2 used to estimate
    #: |d ln rho_inv / dX|. Must be large enough to cross the
    #: `r_X2rho` spline saturation cap at the top of atmosphere
    #: (~1e-4 g/cm^2 for CORSIKA atmospheres) and small enough to
    #: resolve the local derivative in the bulk.
    "fd_span": 0.01,
}

#: Integrator: ``"auto"`` (IMEX for stiff 2D runs, i.e. EM showers, ETD2
#: otherwise), ``"etd2"`` or ``"imex"`` (:ref:`solver-math`, "IMEX step").
integrator = "auto"

#: ETD2 stiffness cap in g/cm^2 below which ``"auto"`` takes IMEX on 2D runs.
imex_auto_dx = 0.5

#: Path of the IMEX integrator (no stiffness caps). eps 0.3 suffices for EM
#: observables; hadron decay products at high altitude need eps <= 0.05.
imex_path = {"eps": 0.05, "dX_max": 5.0}

#: Cap EM integration steps at ``em_step_safety / r_EM``, with ``r_EM`` the
#: spectral radius of the e+/-/gamma off-diagonal block of ``int_m``.
em_adaptive_step = False

#: Safety factor of the EM step cap ``dX = em_step_safety / r_EM`` (g/cm^2).
em_step_safety = 0.12

#: Largest EM block dimension for which ``r_EM`` uses dense ``eigvals``
#: (ARPACK above).
em_step_dense_eig_max = 4000

#: Minimal CR nucleon energy in primary model. If (low energy)
#: hadronic interaction model doesn't properly implement interactions
#: or cross sections, nucleons can "drop through" without cascading

minimal_primary_energy = 3.0

#: Enable default tracking particles, such as pi_numu, pr_mu+, etc.
#: If only total fluxes are of interest, disable this feature to gain
#: performance since the eqution system becomes smaller and sparser
enable_default_tracking = True

#: Ionization and radiative losses according to stopping power tables (PDG)
enable_energy_loss = True

#: Apply stopping power to all charged hadrons with the generic hadron loss
#: table, interpolated in beta-gamma, so low-energy charged hadrons range out.
#: False: only muons (and e+-, see ``enable_em_ion``) carry continuous losses.
generic_losses_all_charged = True

#: Muons in runs without the EM cascade: losses above the fraction v* of the
#: muon energy (bremsstrahlung, pair production, photonuclear, knock-on
#: electrons) as discrete jumps, losses below as a continuous dE/dX, from the
#: base database's ``muon_losses/<medium>`` group. False, or a database without
#: the group: all muon losses continuous (``continuous_losses/<medium>/total``).
muon_loss_split = True

#: Include radiative losses (bremsstrahlung, pair production, photonuclear) in
#: the continuous-loss band. False: the band carries ionization only, for runs
#: with explicit electromagnetic cross sections. ``enable_energy_loss = False``
#: removes the band.
enable_cont_rad_loss = True

#: Fall-back to air production matrices if medium not included in data file
fallback_to_air_cs = True

#: enable EM ionization loss for electrons and positrons
enable_em_ion = True

#: Average the continuous-loss operator through repeated finite steps of size
#: ``loss_step_for_average``. This changes the effective operator.
average_loss_operator = False

#: Step size (dX) for averaging
loss_step_for_average = 1e-1

#: Stencil of the continuous-loss operator ``d/du``, ``u = ln E``
#: (:mod:`MCEq.operators.loss_stencil`):
#:
#: - ``"expfit_low_upwind2"``: expfit interior, second-order upwind rows in
#:   the low-energy layer (``loss_stencil_low_upwind_rows``).
#: - ``"expfit_low_upwind"``: the same with first-order upwind rows.
#: - ``"expfit"``: 7-point exponentially fitted stencil anchored at
#:   ``loss_stencil_alpha0``.
#: - ``"upwind"``, ``"upwind2"``: first-/second-order upwind everywhere.
loss_stencil_method = "expfit_low_upwind2"

#: Number of low-energy rows replaced by the selected upwind stencil when
#: ``loss_stencil_method`` is ``"expfit_low_upwind"`` or
#: ``"expfit_low_upwind2"``. The layer is widened per species where the loss
#: stiffness requires it.
loss_stencil_low_upwind_rows = 8

#: Anchor exponent for the "expfit" stencil. The stencil is constructed to
#: be exact for f = exp(a u) at trial slopes a = -alpha0 + delta around
#: -alpha0; alpha0 ~ 3 covers the typical CR power-law range. The stencil
#: is robust to mis-specifications of order +/- 1.
loss_stencil_alpha0 = 3.0

#: Raise exception when requesting unknown particles from get_solution
excpt_on_missing_particle = False

#: When using modified particle production matrices use
#: isospin symmetries to determine the corresponding
#: modification for neutrons and K0L/K0S
use_isospin_sym = True

#: Helicity-dependent muon decays from analytical expressions. Keep on: the
#: ``decays/unpolarized`` DB dataset halves the K_mu2 channel. Forced off when
#: ``enable_em`` is set.
muon_helicity_dependence = True

#: Coulomb scattering of muons in the 2D transport, with the rates of the
#: database (see :mod:`MCEq.operators.scattering`). Disable only to compare
#: against MC runs with scattering switched off.
muon_multiple_scattering = True

#: Coulomb scattering of e+- in 2D runs with ``enable_em``, with the rates of
#: the 2D EM database (``electromagnetic/<medium>/electron_scattering_rates``,
#: see :mod:`MCEq.operators.scattering`). The 2D EM tables are collinear
#: (production angles ~m_e/E), so without it the EM cascade keeps the angles of
#: its parents.
em_multiple_scattering = True

#: sec(theta) path-elongation correction for the 2D transport. The
#: paraxial solver books all losses per unit axis-projected depth,
#: over-predicting the wide-angle density of species in local
#: production/loss equilibrium (sub-GeV hadrons and muons) by
#: sec(theta). Physics, operator construction and solver integration:
#: :mod:`MCEq.operators.secant`. All angles are relative to the shower axis (like
#: the angular modes), independent of the axis' zenith angle.
#: "auto" (default) and True apply it on every solve with a 2D database, and
#: on 1D databases through :data:`secant_1d_table`; False: off.
secant_theta_transport = "auto"
#: angle theta_max (deg) at which the sec(theta) elongation is clamped:
#: g(theta) = min(sec theta, sec theta_max). Raise toward 90 for more
#: elongation at wide angles at the price of a worse-conditioned
#: coupling operator; 0 switches the elongation off. Valid range [0, 90).
secant_theta_max_deg = 75.0
#: Legendre 2D databases only: remove produced particles moving backward
#: (no albedo) with :func:`MCEq.operators.legendre.backward_removal`. Off
#: transports them as if they moved downward at the cap angle.
legendre_backward_removal = True
#: apply the coupling only to state columns with E_kin (GeV) below this
#: threshold, above which the correction is negligible. None applies it to
#: all energies.
secant_theta_e_max = 31.6
#: 1D databases only: the sec(theta) path elongation from a table of 2D
#: solutions (:mod:`MCEq.operators.secant_table`), which reproduces the
#: angle-integrated 2D spectra of sub-GeV hadrons and muons. "auto" (default):
#: the data manifest's table of the low-energy model, applied when
#: :data:`secant_theta_transport` is on and ``e_min`` < 5 GeV; a file name in
#: ``data_dir`` or a path: always applied; None: plain 1D.
secant_1d_table = "auto"
#: Assume nucleon, pion and kaon cross sections for interactions of
#: rare or exotic particles (mostly relevant for non-compact mode)
assume_nucleon_interactions_for_exotics = True

#: Run-time low-energy model blending in the HDF5 backend. ``model`` supplies
#: the yields and cross sections below ``he_le_transition``; the high-energy
#: models (SIBYLL, QGSJET, EPOS, ...) are tabulated from 80 GeV projectile
#: energy, so without it nothing below that energy produces secondaries.
#: ``None`` loads the selected interaction model unchanged. If the medium has
#: no tables of the default model, MCEqRun runs without blending.
#: ``he_le_trwidth`` is the 10--90% sigmoid width in log10(E/GeV) decades;
#: zero selects a hard switch at ``he_le_transition``.
low_energy_extension = {
    "model": "FLUKA20251",
    "he_le_transition": 80,  # GeV
    "he_le_trwidth": 0.3,  # decades (10--90% width)
    "use_unknown_cs": True,
}

#: Advanced settings (some options might be obsolete/not working)
adv_set = {
    #: Only (anti)nucleons interact; unstable hadrons decay or reach the ground
    "disable_interactions_of_unstable": False,
    #: Disable particle production by charm *projectiles* (interactions)
    "disable_charm_pprod": False,
    #: Restrict projectiles to the listed PDG IDs; antiparticle IDs must be
    #: listed explicitly.
    #: Faster initialization,
    #: For inclusive lepton flux computations:
    #: precision loss ~ 1%, for SIBYLL2.3.X with charm 5% above 10^7 GeV
    #: Might be different for yields (set_single_primary_particle)
    #: For full precision or if in doubt, use []
    "allowed_projectiles": [],  # [2212, 2112, 211, 321, 130, 11, 22],
    #: Disable particle (production). Photons and electrons need not be
    #: listed: they are excluded automatically whenever ``enable_em`` is
    #: off, and included when it is on. The HDF5 reader checks absolute
    #: particle IDs against this list, so a positive ID excludes both signs
    #: there; later interaction-table filtering uses literal IDs.
    "disabled_particles": [],  # 20, 19, 18, 17, 97, 98, 99, 101, 102, 103
    #: Disable leptons coming from prompt hadron decays at the vertex
    "disable_direct_leptons": False,
    #: Switch off decays. E.g., disable muon decay with [13,-13]
    "disable_decays": [],
    #: Force particles (by absolute PDG id, excluding standard_particles) to
    #: be treated as resonances: folded into other particles' matrices, with
    #: no state vector entries of their own. Empty: propagate everything.
    "force_resonance": [],
    #: Force the interaction cross sections to a specific model
    "forced_int_cs": None,
    #: Replace only the meson air cross sections with that from a different model
    "replace_meson_cross_sections_with": None,
}

#: Particles for compact mode
standard_particles = [11, 12, 13, 14, 16, 211, 321, 2212, 2112, 3122, 411, 421, 431]

#: Anti-particles
standard_particles += [-pid for pid in standard_particles]

#: unflavored particles
#: append 221, 223, 333, if eta, omega and phi needed directly
standard_particles += [22, 111, 130, 310]  #: , 221, 223, 333]

#: Loaded ``libmkl_rt`` handle, or None until :func:`load_mkl` loads it.
mkl = None

# Platform probes resolve on first read through __getattr__ (see detect.py)
# and are then cached as module attributes.

_LAZY = {
    "has_mkl": lambda: detect.has_mkl(),
    "has_cuda": lambda: detect.has_cuda(),
    "has_cpu_kernels": lambda: detect.has_cpu_kernels(),
    "mkl_path": lambda: detect.mkl_library_path(),
    "kernel_config": lambda: detect.resolve_kernel(_kernel_config_request),
    "pf": lambda: platform.platform(),
    "prefix": lambda: pathlib.Path(sys.prefix),
}


def __getattr__(name):
    if name == "secant_theta_cap_deg":
        warnings.warn(
            "config.secant_theta_cap_deg is deprecated; use "
            "config.secant_theta_max_deg.",
            DeprecationWarning,
            stacklevel=2,
        )
        return secant_theta_max_deg
    probe = _LAZY.get(name)
    if probe is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = probe()
    globals()[name] = value  # subsequent reads bypass this hook
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))


def load_mkl():
    """Load ``libmkl_rt`` once if it is installed; return the handle or None."""
    global mkl
    if mkl is None and detect.has_mkl():
        from ctypes import cdll

        # The Windows loader on Python 3.10/3.11 does not accept a Path.
        mkl = cdll.LoadLibrary(os.fspath(detect.mkl_library_path()))
    return mkl


#: Environment variables every BLAS MCEq can reach reads when it loads.
_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _publish_thread_env(nthreads):
    """Set the thread environment variables read by BLAS libraries loaded later."""
    for var in _THREAD_ENV:
        os.environ[var] = str(nthreads)


#: Handle of the process-wide BLAS limit, kept alive by :func:`set_threads`.
_blas_limiter = None


def set_threads(nthreads):
    """Set the thread count of the CPU kernels, of MKL and, with threadpoolctl,
    of every other loaded BLAS pool.

    Also sets the thread environment variables for BLAS libraries loaded later.
    """
    global threads, _blas_limiter
    from ctypes import byref, c_int

    threads = nthreads
    if load_mkl() is not None:
        mkl.mkl_set_num_threads(byref(c_int(nthreads)))
    _publish_thread_env(nthreads)

    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        if debug_level >= 2:
            print(
                "threadpoolctl is not installed; only MKL's pool is limited, "
                "and the dense secant GEMMs may contend on a many-core host."
            )
    else:
        # Retain the limiter so a later call can unregister it. It applies to
        # already loaded libraries; the environment settings cover libraries
        # loaded later.
        if _blas_limiter is not None:
            _blas_limiter.unregister()
        _blas_limiter = threadpool_limits(limits=nthreads, user_api="blas")
    if debug_level >= 5:
        print(f"BLAS threads limited to {nthreads}")


#: :func:`set_threads` under its 1.x name (docs/porting_to_v2.md).
set_mkl_threads = set_threads

# Only the environment is published at import: the dlopen and the threadpoolctl
# pass happen on the first explicit set_threads, or never.
_publish_thread_env(threads)


#: Use the EM database's energy grid and skip hadronic interaction and decay
#: channels. The backend still requires the hadronic database for other
#: initialization and loss data.
em_standalone_grid = False


# Compatibility layer for dictionary access to config attributes
# This is deprecated and will be removed in future


class MCEqConfigCompatibility(dict):
    """Deprecated compatibility object containing copied namespace attributes.

    Its dictionary entries are separate from the module attributes and do not
    update module settings. Use ``config.variable`` instead of
    ``config['variable']``.
    """

    def __init__(self, namespace):
        self.__dict__.update(namespace)
        if debug_level > 1:
            warn_str = (
                "Config dictionary is deprecated. "
                + "Use config.variable instead of config['variable']"
            )
            warnings.warn(warn_str, FutureWarning)

    def __setitem__(self, key, value):
        key = key.lower()
        if key not in self.__dict__:
            raise Exception("Unknown config key", key)
        return super(MCEqConfigCompatibility, self).__setitem__(key, value)


config = MCEqConfigCompatibility(globals())


def secant_theta_max():
    """Validated float value of :data:`secant_theta_max_deg`.

    The angle is defined relative to the shower axis (like the angular
    modes themselves) and must lie in [0, 90): sec(theta) diverges at
    90 deg (see :mod:`MCEq.operators.secant`). A value assigned to the
    deprecated name ``secant_theta_cap_deg`` is moved to
    :data:`secant_theta_max_deg` with a ``DeprecationWarning``.
    """
    global secant_theta_max_deg
    if "secant_theta_cap_deg" in globals():
        warnings.warn(
            "config.secant_theta_cap_deg is deprecated; use "
            "config.secant_theta_max_deg.",
            DeprecationWarning,
            stacklevel=2,
        )
        secant_theta_max_deg = globals().pop("secant_theta_cap_deg")
    theta_max = float(secant_theta_max_deg)
    if not 0.0 <= theta_max < 90.0:
        raise ValueError(
            f"config.secant_theta_max_deg = {theta_max:g} is outside the "
            "supported range [0, 90)."
        )
    return theta_max


def secant_enabled(is_2d):
    """True if the sec(theta) coupling applies: a 2D database and
    :data:`secant_theta_transport` set ("auto" or True)."""
    flag = secant_theta_transport
    auto = isinstance(flag, str) and flag.lower() == "auto"
    return bool(is_2d and (auto or flag))


def muon_helicity():
    """True if helicity-dependent muon decays are used: forced off with
    :data:`enable_em`, whose cascade the helicity rows destabilize."""
    return muon_helicity_dependence and not enable_em
