"""Worker timing and duplicate comparisons must not alter saved conformer identities."""

from types import SimpleNamespace
import time

import numpy as np
import pytest
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.cmin import cmin
from aqme.filter import check_rmsd_pass
from aqme.qdescp_utils import auto_pattern
from aqme.utils import runtime_metadata


@pytest.mark.parametrize("workers", [1, 3])
def test_equal_energy_conformers_keep_input_order_despite_worker_delays(tmp_path, monkeypatch, workers):
    obj = cmin.__new__(cmin)
    obj.args = set_options({"program": "mace", "nprocs": workers, "auto_cluster": False})
    obj.args.log = SimpleNamespace(write=lambda message: None)
    obj.name = "mol"
    obj.cmin_folder = tmp_path
    obj.sdwriter = Chem.SDWriter(str(tmp_path / "mol.sdf"))
    obj.sdwriterall = Chem.SDWriter(str(tmp_path / "all.sdf"))
    obj.mols = []
    for index in range(4):
        mol = Chem.MolFromSmiles("CO")
        mol.SetProp("record", str(index))
        conf = Chem.Conformer(2)
        conf.SetAtomPosition(1, (1.4, 0, 0))
        mol.AddConformer(conf)
        obj.mols.append(mol)

    def optimize(mol, *args):
        if mol.GetProp("record") == "1":
            time.sleep(0.03)
        return mol, -1.0, True

    monkeypatch.setattr(obj, "_optimize_with_famex", optimize)
    monkeypatch.setattr(obj, "_determine_charge_mult", lambda file: (0, 1))
    monkeypatch.setattr(obj, "_log_famex_citation", lambda: None)
    monkeypatch.setattr("aqme.cmin.conformer_filters", lambda self, ids, *args: ids)
    obj.compute_cmin("unused.sdf")
    records = [mol.GetProp("record") for mol in Chem.SDMolSupplier(str(tmp_path / "mol.sdf"), removeHs=False)]
    assert records == ["0", "1", "2", "3"]


def test_duplicate_rms_alignment_does_not_move_saved_geometry():
    mol = Chem.MolFromSmiles("CO")
    conf = Chem.Conformer(2)
    conf.SetAtomPosition(0, (0, 0, 0))
    conf.SetAtomPosition(1, (1.4, 0, 0))
    mol.AddConformer(conf)
    other = Chem.Mol(mol)
    other.GetConformer().SetAtomPosition(0, (2, 0, 0))
    other.GetConformer().SetAtomPosition(1, (2, 1.4, 0))
    initial = mol.GetConformer().GetPositions().copy()
    assert not check_rmsd_pass(mol, other, 0.25, False, 100)
    np.testing.assert_array_equal(mol.GetConformer().GetPositions(), initial)


def test_automatic_atomic_targets_have_deterministic_order():
    mol = Chem.MolFromSmiles("FC(Cl)(Br)I")
    targets = auto_pattern([mol, mol], [])
    symbols = [target for target in targets if target in {"F", "C", "Cl", "Br", "I"}]
    assert symbols == sorted(symbols)


def test_runtime_metadata_records_seed_versions_and_thread_settings(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    data = runtime_metadata(set_options({"seed": 7, "nprocs": 8}), "qdescp")
    assert data["requested_options"]["seed"] == 7
    assert data["requested_options"]["nprocs"] == 8
    assert data["descriptor_threads"] == 1
    assert data["thread_environment"]["OMP_NUM_THREADS"] == "1"
    assert data["python"] and data["packages"]["rdkit"]
