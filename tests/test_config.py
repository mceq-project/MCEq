from unittest.mock import patch

import pytest

import MCEq.config as cfg
from MCEq.data import download

DEFAULT_DB = "mceq_db_lext_dpm193_v143.h5"
CUSTOM_DB = "mceq_db_v140reduced_compact.h5"
OLD_DBS = ("mceq_db_lext_dpm193_v140.h5", "mceq_db_lext_dpm191.h5")


# ---------------------------------------------------------------------------
# ensure_db_available
# ---------------------------------------------------------------------------


def test_no_download_when_default_db_checksum_ok(tmp_path, monkeypatch):
    (tmp_path / DEFAULT_DB).write_bytes(b"fake")
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    monkeypatch.setattr(cfg, "mceq_db_fname", DEFAULT_DB)

    with (
        patch("MCEq.data.download._download_file") as mock_dl,
        patch("MCEq.data.download.FileIntegrityCheck") as mock_fic,
    ):
        mock_fic.return_value.succeeded.return_value = True
        download.ensure_db_available(cfg)

    mock_dl.assert_not_called()
    mock_fic.assert_called_once_with(tmp_path / DEFAULT_DB, download.file_checksum)


def test_downloads_when_default_db_checksum_fails(tmp_path, monkeypatch):
    (tmp_path / DEFAULT_DB).write_bytes(b"corrupt")
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    monkeypatch.setattr(cfg, "mceq_db_fname", DEFAULT_DB)

    with (
        patch("MCEq.data.download._download_file") as mock_dl,
        patch("MCEq.data.download.FileIntegrityCheck") as mock_fic,
    ):
        mock_fic.return_value.succeeded.return_value = False
        download.ensure_db_available(cfg)

    mock_dl.assert_called_once_with(
        download.base_url + download.release_tag + DEFAULT_DB,
        tmp_path / DEFAULT_DB,
    )


def test_downloads_when_default_db_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    monkeypatch.setattr(cfg, "mceq_db_fname", DEFAULT_DB)

    with patch("MCEq.data.download._download_file") as mock_dl:
        download.ensure_db_available(cfg)

    mock_dl.assert_called_once_with(
        download.base_url + download.release_tag + DEFAULT_DB,
        tmp_path / DEFAULT_DB,
    )


def test_no_download_for_existing_custom_db(tmp_path, monkeypatch):
    """Non-default DB that exists must not trigger a download or checksum check."""
    (tmp_path / CUSTOM_DB).write_bytes(b"fake")
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    monkeypatch.setattr(cfg, "mceq_db_fname", CUSTOM_DB)

    with (
        patch("MCEq.data.download._download_file") as mock_dl,
        patch("MCEq.data.download.FileIntegrityCheck") as mock_fic,
    ):
        download.ensure_db_available(cfg)

    mock_dl.assert_not_called()
    mock_fic.assert_not_called()


def test_downloads_missing_custom_db(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    monkeypatch.setattr(cfg, "mceq_db_fname", CUSTOM_DB)

    with patch("MCEq.data.download._download_file") as mock_dl:
        download.ensure_db_available(cfg)

    mock_dl.assert_called_once_with(
        download.base_url + download.release_tag + CUSTOM_DB,
        tmp_path / CUSTOM_DB,
    )


@pytest.mark.parametrize("old_name", OLD_DBS)
def test_removes_old_db(tmp_path, monkeypatch, old_name):
    (tmp_path / CUSTOM_DB).write_bytes(b"fake")
    old = tmp_path / old_name
    old.write_bytes(b"old")
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    monkeypatch.setattr(cfg, "mceq_db_fname", CUSTOM_DB)

    with patch("MCEq.data.download._download_file"):
        download.ensure_db_available(cfg)

    assert not old.exists()


def test_no_error_when_old_db_absent(tmp_path, monkeypatch):
    (tmp_path / CUSTOM_DB).write_bytes(b"fake")
    monkeypatch.setattr(cfg, "data_dir", tmp_path)
    monkeypatch.setattr(cfg, "mceq_db_fname", CUSTOM_DB)

    with patch("MCEq.data.download._download_file"):
        download.ensure_db_available(cfg)  # must not raise


class PreFspathCDLL:
    """``ctypes.CDLL.__init__`` as CPython < 3.12 has it, on Windows.

    The ``os.fspath`` call landed in 3.12; before it, the DLL-search-path
    branch subscripts the argument directly, so anything but a string raises
    ``TypeError: argument of type 'WindowsPath' is not iterable``. Standing in
    for the real loader lets a Linux run reject a ``Path`` the way Windows on
    3.10/3.11 does.
    """

    def __init__(self, name, *args, **kwargs):
        assert isinstance(name, str), (
            f"cdll.LoadLibrary got a {type(name).__name__}; ctypes calls "
            "os.fspath on it only from CPython 3.12"
        )
        self.loaded = "/" in name or "\\" in name  # TypeError on a PathLike


def test_load_mkl_passes_a_string_path(monkeypatch):
    """``load_mkl`` hands ``LoadLibrary`` a ``str``: the Windows loader on
    Python 3.10/3.11 cannot take the ``Path`` from ``detect.mkl_library_path``.
    """
    import ctypes

    monkeypatch.setattr(cfg, "mkl", None)
    monkeypatch.setattr(cfg.detect, "has_mkl", lambda: True)
    monkeypatch.setattr(ctypes.cdll, "_dlltype", PreFspathCDLL)

    cfg.load_mkl()

    assert isinstance(cfg.mkl, PreFspathCDLL)


@pytest.mark.parametrize("failure", [None, "truncated", "stream"])
def test_download_publishes_only_complete_file(tmp_path, monkeypatch, failure):
    """Readers keep the old database throughout a download, including failures."""
    outfile = tmp_path / "custom.h5"
    outfile.write_bytes(b"old database")

    class Response:
        headers = {"content-length": "6"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield b"new"
            assert outfile.read_bytes() == b"old database"
            if failure == "stream":
                raise OSError("connection lost")
            if failure != "truncated":
                yield b" db"
            assert outfile.read_bytes() == b"old database"

    monkeypatch.setattr("requests.get", lambda *a, **kw: Response())
    if failure:
        with pytest.raises(OSError):
            download._download_file("https://example.invalid/database", outfile)
        assert outfile.read_bytes() == b"old database"
    else:
        download._download_file("https://example.invalid/database", outfile)
        assert outfile.read_bytes() == b"new db"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["custom.h5"]


# ---------------------------------------------------------------------------
# BLAS thread default follows the environment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env,expected",
    [
        ({"MKL_NUM_THREADS": "3"}, 3),
        ({"OMP_NUM_THREADS": "5"}, 5),
        ({}, None),  # use the default for this CPU
    ],
)
def test_default_thread_count_honours_the_environment(env, expected):
    """A ``*_NUM_THREADS`` set in the environment is the BLAS thread count
    MCEq uses. The default is capped at 16 performance cores."""
    import os
    import subprocess
    import sys

    clean = {
        k: v
        for k, v in os.environ.items()
        if k not in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    }
    clean.update(env)
    out = subprocess.run(
        [sys.executable, "-c", "from MCEq import config; print(config.threads)"],
        env=clean,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if expected is None:
        expected = min(16, cfg._performance_core_count())
    assert int(out) == expected


@pytest.mark.parametrize(
    ("platform", "mkl", "expected"),
    [
        ("linux", True, "cpu_etd2"),
        ("darwin", False, "cpu_etd2"),
        ("win32", True, "mkl_etd2"),
        ("win32", False, "cpu_etd2"),
    ],
)
def test_auto_kernel_order(monkeypatch, platform, mkl, expected):
    """``"auto"`` prefers the CPU kernels, except on Windows, where they run
    on one thread and MKL comes first when installed."""
    from MCEq.config import detect

    monkeypatch.setattr(detect.sys, "platform", platform)
    monkeypatch.setattr(detect, "has_mkl", lambda: mkl)
    monkeypatch.setattr(detect, "has_cpu_kernels", lambda: True)
    assert detect.resolve_kernel("auto") == expected


@pytest.mark.parametrize(
    "name", ["numpy", "numpy_etd2", "accelerate", "accelerate_etd2"]
)
def test_v1_kernel_names_select_cpu(name):
    from MCEq.config import detect

    assert detect.resolve_kernel(name) == "cpu_etd2"
