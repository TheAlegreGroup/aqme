"""Release metadata must have one source and remain usable without backends."""

from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

from aqme import __version__
from aqme._version import AQME_VERSION
from aqme.utils import aqme_ref, aqme_version, runtime_metadata
from aqme.argument_parser import set_options


def test_packaging_and_runtime_share_the_release_version(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    captured = {}
    monkeypatch.setitem(sys.modules, "setuptools", SimpleNamespace(
        setup=lambda **kwargs: captured.update(kwargs),
        find_namespace_packages=lambda **kwargs: ["aqme"],
    ))
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(root / "setup.py"))
    assert captured["version"] == AQME_VERSION == __version__ == aqme_version
    assert AQME_VERSION in captured["download_url"]
    assert f"AQME v {AQME_VERSION}," in aqme_ref
    assert runtime_metadata(set_options({}), "qdescp")["aqme"] == AQME_VERSION


def test_version_import_does_not_load_chemistry_backends():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-S", "-c",
         "import aqme, sys; print(aqme.__version__); "
         "assert not {'rdkit', 'numpy', 'pandas', 'torch', 'famex'} & sys.modules.keys()"],
        cwd=root, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == AQME_VERSION
