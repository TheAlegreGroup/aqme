"""Conformer averaging must use exact identities and current-run results."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.argument_parser import set_options
from aqme.qdescp import PropertyCalculator, qdescp


@pytest.mark.parametrize("debug", [False, True])
def test_averaging_excludes_other_molecules_and_previous_runs(tmp_path, monkeypatch, debug):
    module = importlib.import_module("aqme.qdescp")
    obj = qdescp.__new__(qdescp)
    obj.args = set_options({"debug": debug, "nprocs": 2})
    obj.args.log = SimpleNamespace(write=lambda message: None)
    obj.property_calc = PropertyCalculator(obj.args)
    csv = tmp_path / "molecules.csv"
    pd.DataFrame({"code_name": ["mol", "mol_extra"], "SMILES": ["C", "CC"]}).to_csv(csv, index=False)
    obj.args.csv_name = str(csv)
    sources = []
    for name, smiles in [("mol", "C"), ("mol_extra", "CC")]:
        source = tmp_path / f"{name}_rdkit.sdf"
        with Chem.SDWriter(str(source)) as writer:
            mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
            assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
            for _ in range(2):
                writer.write(mol)
        sources.append(str(source))

    destination = tmp_path / "results"
    destination.mkdir()
    boltz = destination / "boltz"
    boltz.mkdir()
    old_json = destination / "mol_rdkit_conf_99.json"
    old_json.write_text(json.dumps({"total energy": -1000, "HOMO": 9999}))
    count = [2]

    def conformer_data(file, name, ext):
        paths = []
        mols = list(Chem.SDMolSupplier(str(file), removeHs=False))
        for i in range(count[0]):
            path = tmp_path / f"{name}_conf_{i + 1}.xyz"
            Chem.MolToXYZFile(mols[i], str(path))
            paths.append(str(path))
        return paths, [0] * len(paths), [1] * len(paths)

    def descriptor_data(xyz, *args, **kwargs):
        return {
            "total energy": -1.0,
            "HOMO": 20.0 if Path(xyz).stem.startswith("mol_extra_") else 10.0,
        }

    def assign_properties(data, *args, **kwargs):
        data["prefixes_atom_prop"] = []
        return data

    monkeypatch.setattr(obj, "_get_conformer_data", conformer_data)
    monkeypatch.setattr(module, "auto_pattern", lambda mols, patterns: [])
    monkeypatch.setattr(module, "calculate_morfeus_descriptors", descriptor_data)
    monkeypatch.setattr(module, "get_rdkit_properties", lambda self, data, mol: data)
    monkeypatch.setattr(module, "collect_descp_lists", lambda: {
        "atom_props": [], "mol_props": ["HOMO"], "interpret_atoms": [], "denovo_atoms": [],
    })
    monkeypatch.setattr(obj, "assign_atomic_properties", assign_properties)
    monkeypatch.setattr(obj, "write_csv_boltz_data", lambda destination: None)

    for n_confs in [2, 1]:
        count[0] = n_confs
        obj.qdescp_descriptor_workflow(sources, destination, boltz, [])
        assert json.loads((boltz / "mol_boltz.json").read_text())["HOMO"] == 10.0
        assert json.loads((boltz / "mol_extra_boltz.json").read_text())["HOMO"] == 20.0
        assert len(obj._find_conformer_jsons(destination, "mol")) == n_confs
        assert len(obj._find_conformer_jsons(destination, "mol_extra")) == n_confs
        assert old_json.exists()


def test_existing_json_files_are_not_implicitly_reused(tmp_path):
    (tmp_path / "mol_conf_0.json").write_text("{}")
    obj = qdescp.__new__(qdescp)
    assert obj._find_conformer_jsons(tmp_path, "mol") == []
