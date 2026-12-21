"""Failed descriptor calculations must not become successful conformer results."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from aqme.argument_parser import set_options
from aqme.qdescp import qdescp
from aqme.qdescp_utils import morfeus_ptb_descps


@pytest.mark.parametrize("failure", [None, "calculation", "empty", "nan", "inf", "assignment", "missing_xyz", "truncated_xyz"])
def test_descriptor_failure_moves_work_to_failed_and_does_not_register_result(tmp_path, monkeypatch, failure):
    module = importlib.import_module("aqme.qdescp")
    obj = qdescp.__new__(qdescp)
    obj.args = set_options({})
    obj.args.invalid_calcs = []
    obj.args.log = SimpleNamespace(write=lambda message: None)
    source = tmp_path / "mol.sdf"
    source.write_text("source")
    destination = tmp_path / "results"
    work = destination / "mol_conf_0"
    work.mkdir(parents=True)
    xyz = work / "mol_conf_0.xyz"
    if failure != "missing_xyz":
        xyz.write_text("2\n\nC 0 0 0\n" + ("O 1.4 0 0\n" if failure != "truncated_xyz" else ""))
    paths = {"xyz": str(xyz), "json": str(work / "mol_conf_0.json")}
    obj._descriptor_sdf_by_source = {}
    obj._conformer_owner_by_source = {str(source.resolve()): "mol"}
    obj._conformer_results = {"mol": []}
    monkeypatch.setattr(obj, "run_opt_xtb", lambda *args: (True, paths))

    def descriptors(*args, **kwargs):
        if failure == "calculation":
            raise RuntimeError("calculation failed")
        if failure == "empty":
            return {}
        return {"total energy": float(failure) if failure in {"nan", "inf"} else -1.0, "HOMO": None}

    def assign(data, *args, **kwargs):
        if failure == "assignment":
            raise RuntimeError("atom assignment failed")
        return data

    monkeypatch.setattr(module, "calculate_morfeus_descriptors", descriptors)
    monkeypatch.setattr(obj, "assign_atomic_properties", assign)
    obj._process_single_conformer(destination, str(source), str(xyz), 0, 1, "mol_conf_0", [], [])
    success = failure is None
    assert (destination / "mol_conf_0.json").exists() == success
    assert (destination / "failed" / "mol_conf_0").exists() != success
    assert len(obj._conformer_results["mol"]) == int(success)
    assert (str(source) in obj.args.invalid_calcs) != success


def test_ptb_initialization_failure_returns_missing_properties(monkeypatch):
    module = importlib.import_module("aqme.qdescp_utils")

    def fail(*args, **kwargs):
        raise RuntimeError("PTB failed")

    monkeypatch.setattr(module, "XTB", fail)
    obj = SimpleNamespace(args=SimpleNamespace(log=SimpleNamespace(write=lambda message: None)))
    result = morfeus_ptb_descps(obj, [6, 8], [[0, 0, 0], [1.4, 0, 0]], {}, 0, 0, {})
    assert result["HOMO"] is None
    assert result["Dipole moment"] is None
    assert result["Partial charge"] is None
