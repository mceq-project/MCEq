"""Default thread count on hybrid CPUs: the performance cores only."""

import pytest

from MCEq import config


def _sysfs(tmp_path, capacities=None, cpu_core=None):
    if cpu_core is not None:
        (tmp_path / "cpu_core").mkdir()
        (tmp_path / "cpu_core" / "cpus").write_text(cpu_core + "\n")
    for cpu, cap in (capacities or {}).items():
        d = tmp_path / "system" / "cpu" / f"cpu{cpu}"
        d.mkdir(parents=True)
        (d / "cpu_capacity").write_text(f"{cap}\n")
    return str(tmp_path)


def test_cpu_list():
    assert config._cpu_list("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}


def test_intel_hybrid_cpu_core(tmp_path):
    root = _sysfs(tmp_path, cpu_core="0-11")
    assert config._performance_cpus_linux(root) == set(range(12))


def test_big_little_capacity(tmp_path):
    root = _sysfs(tmp_path, capacities={0: 446, 1: 446, 2: 1024, 3: 1024, 4: 871})
    assert config._performance_cpus_linux(root) == {2, 3}


@pytest.mark.parametrize("capacities", [{0: 1024, 1: 1024}, {}])
def test_uniform_cpu_is_not_hybrid(tmp_path, capacities):
    assert config._performance_cpus_linux(_sysfs(tmp_path, capacities)) is None


def test_default_threads_use_performance_cores(monkeypatch):
    for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(config, "_performance_core_count", lambda: 6)
    assert config._default_threads() == 6
    monkeypatch.setattr(config, "_performance_core_count", lambda: 48)
    assert config._default_threads() == 16


def test_environment_overrides_performance_cores(monkeypatch):
    for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "18")
    monkeypatch.setattr(config, "_performance_core_count", lambda: 6)
    assert config._default_threads() == 18
