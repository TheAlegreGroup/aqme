"""Read conformer results and input tables once without retaining stale data."""

import importlib
import json
from types import SimpleNamespace

import pytest

from aqme.qdescp import qdescp
from aqme.qdescp_utils import full_level_boltz


def test_averaging_reads_each_json_once_for_many_properties(tmp_path, monkeypatch):
    module = importlib.import_module("aqme.qdescp_utils")
    files = []
    for index in range(3):
        path = tmp_path / f"conf_{index}.json"
        path.write_text(json.dumps({f"prop_{j}": index + j for j in range(20)}))
        files.append(str(path))
    original = module.read_json
    reads = []
    monkeypatch.setattr(module, "read_json", lambda file: (reads.append(file), original(file))[1])
    result = full_level_boltz({"atom_props": [], "mol_props": [f"prop_{j}" for j in range(20)]}, files, [0, 0, 0], [], {})
    assert reads == files
    assert result["prop_0"] == pytest.approx(1.0)
    assert result["prop_19"] == pytest.approx(20.0)


def test_preloaded_conformers_do_not_reopen_json_files(monkeypatch):
    module = importlib.import_module("aqme.qdescp_utils")
    monkeypatch.setattr(module, "read_json", lambda file: pytest.fail("Already loaded conformers must not be reread"))
    result = full_level_boltz({"atom_props": [], "mol_props": ["HOMO"]}, ["a", "b"], [0, 0], [], {}, conformer_data=[{"HOMO": 1}, {"HOMO": 3}])
    assert result["HOMO"] == pytest.approx(2.0)


def test_input_csv_cache_isolated_and_invalidated_on_file_change(tmp_path, monkeypatch):
    module = importlib.import_module("aqme.qdescp")
    csv = tmp_path / "input.csv"
    csv.write_text("code_name,SMILES\nmol,C\n")
    obj = qdescp.__new__(qdescp)
    obj.args = SimpleNamespace(csv_name=str(csv))
    original = module.pd.read_csv
    reads = []
    monkeypatch.setattr(module.pd, "read_csv", lambda *args, **kwargs: (reads.append(args[0]), original(*args, **kwargs))[1])
    first = obj._read_input_csv()
    first.loc[0, "code_name"] = "mutated"
    assert obj._read_input_csv().loc[0, "code_name"] == "mol"
    assert len(reads) == 1
    csv.write_text("code_name,SMILES\nnew_molecule,CC\n")
    assert obj._read_input_csv().loc[0, "code_name"] == "new_molecule"
    assert len(reads) == 2
