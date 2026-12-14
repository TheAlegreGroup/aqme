"""Installation hints must name the dependency that actually failed."""

from types import SimpleNamespace

import pytest
import yaml
from pathlib import Path

from aqme.argument_parser import set_options
from aqme.cmin import cmin
from aqme.utils import obabel_version


def test_openbabel_hint_matches_environment_version():
    root = Path(__file__).resolve().parents[1]
    environment = yaml.safe_load((root / "environment" / "env_aqme.yaml").read_text())
    assert f"openbabel={obabel_version}" in environment["dependencies"]


def test_missing_symmetry_library_reports_native_build_requirements():
    obj = cmin.__new__(cmin)
    messages = []
    obj.args = set_options({"program": "xtb"})
    obj.args.log = SimpleNamespace(write=messages.append, finalize=lambda: None)
    with pytest.raises(SystemExit) as error:
        obj._abort_backend_dependency_error(ModuleNotFoundError("No module named 'molsymm'", name="molsymm"))
    message = "".join(messages)
    assert error.value.code == 1
    assert "pip install libmolsymm" in message
    assert "C++20" in message and "Build Tools" in message
