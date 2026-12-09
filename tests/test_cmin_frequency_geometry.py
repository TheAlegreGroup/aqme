"""Frequencies must describe the final SDF records without moving their atoms."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from ase.calculators.morse import MorsePotential
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.cmin import cmin


def make_mol(smiles, distance):
    mol = Chem.MolFromSmiles(smiles)
    conf = Chem.Conformer(2)
    conf.SetAtomPosition(0, (0.0, 0.0, 0.0))
    conf.SetAtomPosition(1, (distance, 0.0, 0.0))
    mol.AddConformer(conf)
    return mol


@pytest.mark.parametrize("backend", ["tblite", "mace"])
def test_frequency_backend_evaluates_exact_input_without_optimizer(monkeypatch, backend):
    obj = cmin.__new__(cmin)
    obj.args = set_options({"program": backend, "constraints_atoms": [7]})
    obj.args.log = SimpleNamespace(write=lambda message: None)
    mol = make_mol("[H:7][H:19]", 1.3456789)
    positions = mol.GetConformer().GetPositions().copy()
    seen = []

    def create_calculator(**kwargs):
        assert kwargs["backend"] == backend
        assert kwargs["charge"] == kwargs["default_charge"] == 1
        assert kwargs["mult"] == kwargs["default_spin"] == 2
        assert kwargs["needs_hessian"] is True
        assert cmin._tblite_lock.locked() == (backend == "tblite")
        return MorsePotential(r0=0.75)

    class FixedGeometryAnalysis:
        def __init__(self, atoms, calc, verbose):
            np.testing.assert_array_equal(atoms.get_positions(), positions)
            assert atoms.info == {"charge": 1, "spin": 2}
            atoms.calc = calc
            # Evaluate real ASE forces at this deliberately nonstationary point.
            assert np.linalg.norm(atoms.get_forces()) > 0
            seen.append(atoms)

        def get_frequencies(self):
            assert cmin._tblite_lock.locked() == (backend == "tblite")
            return np.array([-120.0, 50.0])

        def get_normal_modes(self):
            return np.eye(6)[:, :2]

    def no_optimization(**kwargs):
        pytest.fail("Frequency analysis must not start an optimizer")

    monkeypatch.setitem(sys.modules, "famex", SimpleNamespace(Explorer=no_optimization))
    monkeypatch.setitem(sys.modules, "famex.backends", SimpleNamespace(create_calculator=create_calculator))
    monkeypatch.setitem(sys.modules, "famex.analysis.frequency", SimpleNamespace(FrequencyAnalysis=FixedGeometryAnalysis))
    def direct_frequencies(atoms, charge, mult):
        assert (charge, mult) == (1, 2)
        assert cmin._tblite_lock.locked()
        analyzer = FixedGeometryAnalysis(atoms, MorsePotential(r0=0.75), verbose=0)
        return analyzer.get_frequencies(), analyzer.get_normal_modes()

    monkeypatch.setattr("aqme.tblite_backend.calculate_frequencies", direct_frequencies)
    result = obj._calculate_frequencies(mol, "saved_conf_0", 1, 2)
    assert result["frequencies"] == [-120.0, 50.0]
    assert result["n_negative"] == 1
    assert len(seen) == 1
    np.testing.assert_array_equal(mol.GetConformer().GetPositions(), positions)


@pytest.mark.parametrize("auto_cluster", [False, True])
@pytest.mark.parametrize("first_fails", [False, True])
def test_frequency_report_matches_saved_records_after_final_clustering(
    tmp_path, monkeypatch, auto_cluster, first_fails
):
    obj = cmin.__new__(cmin)
    obj.args = set_options({"program": "mace", "freq": True, "auto_cluster": auto_cluster, "sample": 2, "nprocs": 1})
    obj.args.log = SimpleNamespace(write=lambda message: None)
    obj.name = "molecule"
    obj.cmin_folder = tmp_path
    output = tmp_path / "molecule.sdf"
    obj.sdwriter = Chem.SDWriter(str(output))
    obj.sdwriterall = Chem.SDWriter(str(tmp_path / "all.sdf"))
    obj.mols = [make_mol("CO", distance) for distance in [1.1234567, 1.2345678, 2.1234567]]
    for index, mol in enumerate(obj.mols):
        mol.SetIntProp("source_id", index)

    monkeypatch.setattr(obj, "_determine_charge_mult", lambda file: (0, 1))
    monkeypatch.setattr(obj, "_log_famex_citation", lambda: None)
    monkeypatch.setattr(obj, "_optimize_with_famex", lambda mol, *args: (mol, float(mol.GetIntProp("source_id")), True))
    monkeypatch.setattr("aqme.cmin.conformer_filters", lambda self, ids, *args: ids)
    calls = []

    def analyze(mol, label, charge, mult):
        saved = list(Chem.SDMolSupplier(str(output), removeHs=False))
        index = len(calls)
        assert len(saved) == (2 if auto_cluster else 3)
        np.testing.assert_array_equal(mol.GetConformer().GetPositions(), saved[index].GetConformer().GetPositions())
        calls.append(label)
        if first_fails and index == 0:
            return None
        return {"conf_label": label, "frequencies": [100.0], "n_negative": 0, "imaginary_analysis": []}

    monkeypatch.setattr(obj, "_calculate_frequencies", analyze)
    obj.compute_cmin("unused.sdf")
    assert len(calls) == (2 if auto_cluster else 3)
    report = (tmp_path / "frecuencies.dat").read_text()
    expected_records = list(range(2 if first_fails else 1, len(calls) + 1))
    records = [int(line.rsplit(":", 1)[1]) for line in report.splitlines() if line.startswith("SDF record")]
    assert records == expected_records
    assert report.count(f"SDF file: {output}") == len(expected_records)
