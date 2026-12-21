"""Frozen atoms must reach the optimizer with the correct atom indices."""

import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.morse import MorsePotential
from ase.optimize import BFGS
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.cmin import cmin
from aqme.qdescp import qdescp


def runner(constraints, mapped=True):
    obj = cmin.__new__(cmin)
    obj.args = set_options({"constraints_atoms": constraints})
    obj.args.log = SimpleNamespace(write=lambda message: None)
    mol = Chem.MolFromSmiles("[CH3:7][OH:19]" if mapped else "CO")
    return obj, mol


@pytest.mark.parametrize("constraints", [[7], [[7]], np.array([7]), "[7]"])
def test_atom_map_numbers_become_zero_based_frozen_indices(constraints):
    obj, mol = runner(constraints)
    assert obj._build_famex_constraints(mol) == "fix 0"


def test_unmapped_indices_and_internal_constraints_can_be_combined():
    obj, mol = runner([0, [0]], mapped=False)
    obj.args.constraints_dist = [[0, 1, 1.4]]
    assert obj._build_famex_constraints(mol) == "fix 0; fixinternals_bond 0,1 value=1.4"
    assert obj.args.constraints_atoms == [0, [0]]


@pytest.mark.parametrize("constraints", [[-1], [2], [[0, 1]], [0.5], ["bad"]])
def test_invalid_frozen_indices_are_rejected(constraints):
    obj, mol = runner(constraints, mapped=False)
    with pytest.raises(ValueError, match="constraints_atoms"):
        obj._build_famex_constraints(mol)


def test_famex_constraint_parser_freezes_position_during_real_ase_optimization():
    from famex.constraints.parser import parse_constraints

    obj, mol = runner([0], mapped=False)
    atoms = Atoms("H2", positions=[[0, 0, 0], [1.6, 0, 0]])
    atoms.calc = MorsePotential(r0=0.8)
    parse_constraints(obj._build_famex_constraints(mol), atoms)
    initial = atoms.get_positions().copy()
    BFGS(atoms, logfile=None).run(fmax=0.01, steps=100)
    np.testing.assert_array_equal(atoms.positions[0], initial[0])
    assert np.linalg.norm(atoms.positions[1] - initial[1]) > 0.1


@pytest.mark.parametrize("constraints", [[7], [[7]]])
def test_qdescp_preflight_accepts_frozen_atom_lists(tmp_path, monkeypatch, constraints):
    module = importlib.import_module("aqme.qdescp")
    obj = qdescp.__new__(qdescp)
    obj.args = set_options({"constraints_atoms": constraints, "boltz": False, "debug": True})
    obj.args.log = SimpleNamespace(write=lambda message: None)
    mol = Chem.MolFromSmiles("[CH3:7][OH:19]")
    monkeypatch.setattr(module, "get_mols_qdescp", lambda files: [mol])
    monkeypatch.setattr(module, "mol_from_sdf_or_mol_or_mol2", lambda *args: [mol])
    monkeypatch.setattr(obj, "gather_files_and_run", lambda *args: None)
    obj.qdescp_descriptor_workflow([str(tmp_path / "mol.sdf")], tmp_path, tmp_path, [])
