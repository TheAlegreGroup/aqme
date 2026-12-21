"""CMIN process transport must preserve properties and coordinate precision."""

import importlib
import pickle
from concurrent.futures import Future

import numpy as np
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.cmin import cmin, _run_famex_serialized_worker


def molecule(index):
    mol = Chem.MolFromSmiles("[CH3:7][OH:19]")
    mol.SetProp("_Name", f"source_{index}")
    mol.SetProp("SMILES_INPUT", "[CH3:7][OH:19]")
    mol.SetProp("_AQME_ORIGINAL_SMILES", "original mapped SMILES")
    mol.SetIntProp("record", index)
    mol.GetAtomWithIdx(0).SetProp("custom_atom_label", "carbon")
    mol.GetBondWithIdx(0).SetProp("_private_bond_label", "bond")
    conf = Chem.Conformer(2)
    conf.SetAtomPosition(0, (0.123456789012345, 0, 0))
    conf.SetAtomPosition(1, (1.23456789012345, 0, 0))
    mol.AddConformer(conf)
    return mol


def assert_properties(mol, index):
    assert mol.GetProp("_Name") == f"source_{index}"
    assert mol.GetProp("SMILES_INPUT") == "[CH3:7][OH:19]"
    assert mol.GetProp("_AQME_ORIGINAL_SMILES") == "original mapped SMILES"
    assert mol.GetIntProp("record") == index
    assert mol.GetAtomWithIdx(0).GetProp("custom_atom_label") == "carbon"
    assert mol.GetBondWithIdx(0).GetProp("_private_bond_label") == "bond"
    assert [atom.GetAtomMapNum() for atom in mol.GetAtoms()] == [7, 19]


def test_serialized_worker_preserves_both_directions_without_global_settings(monkeypatch):
    module = importlib.import_module("aqme.cmin")
    original = molecule(2)
    settings = Chem.GetDefaultPickleProperties()

    def worker(mol, *args):
        assert_properties(mol, 2)
        mol.SetProp("worker_result", "retained")
        return mol, -2.0, True, "ok"

    monkeypatch.setattr(module, "_run_famex_worker", worker)
    payload = original.ToBinary(Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble)
    result = _run_famex_serialized_worker(pickle.loads(pickle.dumps(payload)))
    payload, energy, ok, _ = pickle.loads(pickle.dumps(result))
    returned = Chem.Mol(payload)
    assert_properties(returned, 2)
    assert returned.GetProp("worker_result") == "retained"
    np.testing.assert_array_equal(returned.GetConformer().GetPositions(), original.GetConformer().GetPositions())
    assert (energy, ok) == (-2.0, True)
    assert Chem.GetDefaultPickleProperties() == settings


def test_compute_cmin_preserves_metadata_with_process_executor(tmp_path, monkeypatch):
    module = importlib.import_module("aqme.cmin")
    obj = cmin.__new__(cmin)
    obj.args = set_options({"program": "tblite", "nprocs": 2, "auto_cluster": False})
    obj.args.log = type("Log", (), {"write": lambda self, message: None})()
    obj.name = "molecules"
    obj.cmin_folder = tmp_path
    obj.sdwriter = Chem.SDWriter(str(tmp_path / "filtered.sdf"))
    obj.sdwriterall = Chem.SDWriter(str(tmp_path / "all.sdf"))
    obj.mols = [molecule(i) for i in range(3)]
    submitted = []

    class ProcessTransport:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, *args):
            submitted.append(function)
            future = Future()
            future.set_result(pickle.loads(pickle.dumps(function(*pickle.loads(pickle.dumps(args))))))
            return future

    def optimize(mol, *args):
        assert_properties(mol, mol.GetIntProp("record"))
        return mol, float(mol.GetIntProp("record")), True

    def filters(self, ids, energies, mols):
        for mol in mols:
            assert_properties(mol, mol.GetIntProp("record"))
        return ids

    monkeypatch.setattr(module.concurrent.futures, "ProcessPoolExecutor", ProcessTransport)
    monkeypatch.setattr(module, "_spawn_is_safe", lambda: True)
    monkeypatch.setattr(module, "_run_famex_worker", lambda mol, *args: (*optimize(mol), "ok"))
    monkeypatch.setattr(obj, "_optimize_with_famex", optimize)
    monkeypatch.setattr(obj, "_determine_charge_mult", lambda file: (0, 1))
    monkeypatch.setattr(obj, "_log_famex_citation", lambda: None)
    monkeypatch.setattr(module, "conformer_filters", filters)
    obj.compute_cmin("unused.sdf")
    assert submitted == [_run_famex_serialized_worker] * 2
    saved = list(Chem.SDMolSupplier(str(tmp_path / "filtered.sdf"), removeHs=False))
    assert [mol.GetProp("_Name") for mol in saved] == ["source_0", "source_1", "source_2"]
