"""Output names must preserve dots and reject basename collisions."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from rdkit import Chem

from aqme.csearch import csearch
from aqme.qprep import qprep
from aqme.qcorr_utils import _convert_and_save_json
from aqme.utils import load_variables, validate_input_stems


@pytest.mark.parametrize("names", [("mol.sdf", "mol.xyz"), ("same/mol.sdf", "other/mol.sdf"), ("Mol.sdf", "mol.sdf")])
def test_colliding_input_stems_are_rejected(names):
    with pytest.raises(ValueError, match="unique basenames"):
        validate_input_stems(names)


def test_collision_is_checked_before_module_outputs_are_opened(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    files = [tmp_path / "mol.sdf", tmp_path / "mol.xyz"]
    for file in files:
        file.write_text("source")
    with pytest.raises(ValueError, match="same output basename"):
        load_variables({"files": files}, "cmin", create_dat=False)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["mol.sdf", "mol.xyz"]


def test_distinct_dotted_names_create_distinct_qprep_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    inputs = []
    for name in ["mol.v1", "mol.v2"]:
        path = tmp_path / f"{name}.sdf"
        with Chem.SDWriter(str(path)) as writer:
            writer.write(Chem.MolFromSmiles("CO"))
        inputs.append(str(path))
    qprep(files=inputs, program="gaussian", qm_input="HF STO-3G", destination=str(tmp_path / "inputs"))
    assert {path.name for path in (tmp_path / "inputs").glob("*.com")} == {"mol.v1_conf_1.com", "mol.v2_conf_1.com"}


def test_qcorr_json_preserves_dotted_basename(tmp_path):
    for name in ["mol.v1", "mol.v2"]:
        _convert_and_save_json({"source": name}, str(tmp_path / f"{name}.log"))
    assert {path.name for path in tmp_path.iterdir()} == {"mol.v1.json", "mol.v2.json"}


def test_csearch_rejects_repeated_job_names_before_launch(monkeypatch):
    obj = csearch.__new__(csearch)
    messages = []
    obj.args = SimpleNamespace(log=SimpleNamespace(write=messages.append, finalize=lambda: None))
    monkeypatch.setattr(obj, "_execute_jobs", lambda *args: pytest.fail("No jobs may start"))
    with pytest.raises(SystemExit):
        obj.run_csearch([("C", "mol"), ("CO", "mol")])
    assert "unique code_name" in "".join(messages)
