"""User identifiers must survive file generation, averaging and CSV joins."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.qdescp import qdescp


def runner():
    obj = qdescp.__new__(qdescp)
    obj.args = set_options({})
    obj.args.log = SimpleNamespace(write=lambda message: None)
    return obj


def test_direct_file_identifiers_are_preserved_through_csv_join(tmp_path):
    obj = runner()
    codes = ["mol_1_rdkit", "mol_2_rdkit", "mol_1", "mol_extra", "mol_boltz"]
    obj.args.files = [str(tmp_path / f"{code}.sdf") for code in codes]
    temp_csv = tmp_path / "AQME_run.csv"
    assert obj._get_code_names(temp_csv) == codes
    assert pd.read_csv(temp_csv)["code_name"].tolist() == codes
    boltz = tmp_path / "boltz"
    boltz.mkdir()
    for i, code in enumerate(codes):
        (boltz / f"{code}_boltz.json").write_text(json.dumps({"HOMO": float(i)}))
    (boltz / "mol_unknown_boltz.json").write_text('{"HOMO": 999}')
    descriptors = obj._process_boltz_json_files(tmp_path, codes)
    result = obj._prepare_combined_dataframe(descriptors)
    assert result["code_name"].tolist() == codes
    assert result["HOMO"].tolist() == list(range(len(codes)))
    assert "normalized_code_name" not in descriptors.columns


def test_csv_identifiers_are_joined_exactly_without_suffix_inference(tmp_path):
    obj = runner()
    codes = ["mol_1", "mol_2", "mol_1_rdkit", "mol_extra"]
    csv = tmp_path / "input.csv"
    pd.DataFrame({"code_name": codes, "SMILES": ["C"] * 4, "target": [1, 2, 3, 4]}).to_csv(csv, index=False)
    obj.args.csv_name = str(csv)
    data = pd.DataFrame({"code_name": list(reversed(codes)), "HOMO": [40, 30, 20, 10]})
    result = obj._prepare_combined_dataframe(data)
    assert result["code_name"].tolist() == codes
    assert result["HOMO"].tolist() == [10, 20, 30, 40]
    assert result["target"].tolist() == [1, 2, 3, 4]
    assert obj._map_json_to_code_name(tmp_path / "mol_1_rdkit_boltz.json", codes) == "mol_1_rdkit"
    assert obj._map_json_to_code_name(tmp_path / "mol_unknown_boltz.json", codes) is None
    with pytest.raises(pd.errors.MergeError):
        obj._prepare_combined_dataframe(pd.concat([data, data.iloc[:1]], ignore_index=True))


def test_generated_source_mapping_survives_cmin(tmp_path, monkeypatch):
    obj = runner()
    module = importlib.import_module("aqme.qdescp")
    rows = [
        {"code_name": code, "generation_key": (code,), "metadata": {}}
        for code in ["mol_1", "mol_1_rdkit"]
    ]
    monkeypatch.setattr(obj, "_get_qdescp_input_rows", lambda df: rows)
    sources = []
    for row in rows:
        path = tmp_path / f"{row['code_name']}_rdkit.sdf"
        with Chem.SDWriter(str(path)) as writer:
            writer.write(Chem.MolFromSmiles("C"))
        sources.append(str(path))
    files = obj._collect_qdescp_csearch_files(tmp_path, sources, None)
    assert [obj._get_molecule_name(file) for file in files] == ["mol_1", "mol_1_rdkit"]

    def cmin(**kwargs):
        destination = Path(kwargs["destination"])
        destination.mkdir()
        for source in kwargs["files"]:
            (destination / f"{Path(source).stem}_xtb.sdf").write_bytes(Path(source).read_bytes())

    monkeypatch.setattr(module, "CMIN", cmin)
    optimized = obj._run_qdescp_cmin(files, tmp_path, tmp_path / "optimized")
    assert [obj._get_molecule_name(file) for file in optimized] == ["mol_1", "mol_1_rdkit"]
