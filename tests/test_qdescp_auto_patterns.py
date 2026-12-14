"""Automatically found heavy atoms must survive validation and extraction."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.qdescp import qdescp
from aqme.qdescp_utils import (
    AUTO_FUNCTIONAL_GROUPS, auto_pattern, get_atom_matches, remove_invalid_smarts,
)

pytestmark = pytest.mark.fast


def runner():
    app = qdescp.__new__(qdescp)
    app.args = set_options({})
    app.messages = []
    app.args.log = SimpleNamespace(write=app.messages.append)
    return app


def molecules(smiles):
    return [Chem.AddHs(Chem.MolFromSmiles(value)) for value in smiles]


def assign(app, mol, targets, tmp_path):
    source = tmp_path / "molecule.sdf"
    with Chem.SDWriter(str(source)) as writer:
        writer.write(mol)
    values = [100.0 + index for index in range(mol.GetNumAtoms())]
    result = app.assign_atomic_properties(
        {"Partial charge": values}, "molecule", ["Partial charge"], targets,
        structure_file=source,
    )
    return result, values


def test_aminoalcohols_automatically_include_oxygen_and_nitrogen(tmp_path):
    fixture = (Path(__file__).resolve().parents[1] /
               "Example_workflows/QDESCP_descriptor_gen/Organics_CSV_SMILES/CSV/aminoalcohols.csv")
    mols = molecules(pd.read_csv(fixture)["SMILES"])
    app = runner()
    targets = auto_pattern(mols, [])
    assert targets == ["N", "O"]
    assert remove_invalid_smarts(app, mols, targets) == targets
    assert any('Pattern "O" validated' in message for message in app.messages)
    for mol in mols:
        data, values = assign(app, mol, targets, tmp_path)
        for symbol in ("O", "N"):
            atom = next(atom for atom in mol.GetAtoms() if atom.GetSymbol() == symbol)
            assert data[f"{symbol}_Partial charge"] == values[atom.GetIdx()]


@pytest.mark.parametrize("smiles, symbol", [
    (["CCO", "CCCO"], "O"),
    (["CCN", "CCCN"], "N"),
    (["CCNC", "CCCNC"], "N"),
    (["CCS", "CCCS"], "S"),
    (["CCO", "c1ccoc1"], "O"),
    (["CCN", "c1ccncc1"], "N"),
    (["CCS", "c1ccsc1"], "S"),
])
def test_unique_hydroxyl_amine_and_thiol_heavy_atoms_use_atomic_targets(tmp_path, smiles, symbol):
    mols = molecules(smiles)
    app = runner()
    targets = auto_pattern(mols, [])
    assert targets == [symbol]
    assert remove_invalid_smarts(app, mols, targets) == targets
    for mol in mols:
        matches, _ = get_atom_matches(app, symbol, mol)
        assert len(matches) == len(matches[0]) == 1
        index = matches[0][0]
        assert mol.GetAtomWithIdx(index).GetSymbol() == symbol
        data, values = assign(app, mol, targets, tmp_path)
        assert data[f"{symbol}_Partial charge"] == values[index]


@pytest.mark.parametrize("smiles, label, symbol", [
    (["COCCO", "CCOCCO"], "O-H", "O"),
    (["CN(C)CCN", "CCN(C)CCN"], "N-H", "N"),
    (["CN(C)CCNC", "CCN(C)CCNC"], "N-H", "N"),
    (["CSCCS", "CCSCCS"], "S-H", "S"),
])
def test_group_queries_select_the_right_heavy_atom_when_element_repeats(tmp_path, smiles, label, symbol):
    mols = molecules(smiles)
    app = runner()
    targets = auto_pattern(mols, [])
    assert targets == [label]
    assert remove_invalid_smarts(app, mols, targets) == targets
    for mol in mols:
        matches, _ = get_atom_matches(app, label, mol)
        assert len(matches) == len(matches[0]) == 1
        index = matches[0][0]
        atom = mol.GetAtomWithIdx(index)
        assert atom.GetSymbol() == symbol
        assert any(neighbor.GetAtomicNum() == 1 for neighbor in atom.GetNeighbors())
        data, values = assign(app, mol, targets, tmp_path)
        assert data[f"{label}_{symbol}_Partial charge"] == values[index]


@pytest.mark.parametrize("label, smiles", [
    ("O=C[H]", "CC=O"),
    ("O=CO[H]", "CC(=O)O"),
    ("O=COC", "CC(=O)OC"),
    ("O=C[O-]", "CC(=O)[O-]"),
    ("O-H", "CCO"),
    ("N-H", "CCN"),
    ("N-H", "CCNC"),
    ("S-H", "CCS"),
])
def test_group_aliases_use_the_same_heavy_atom_query_at_every_stage(tmp_path, label, smiles):
    mol = molecules([smiles])[0]
    app = runner()
    assert label in auto_pattern([mol, mol], [label])
    assert remove_invalid_smarts(app, [mol, mol], [label]) == [label]
    matches, _ = get_atom_matches(app, label, mol)
    expected = mol.GetSubstructMatches(Chem.MolFromSmarts(AUTO_FUNCTIONAL_GROUPS[label]))
    assert matches == expected and len(matches) == 1
    assert all(mol.GetAtomWithIdx(index).GetAtomicNum() > 1 for index in matches[0])
    data, _ = assign(app, mol, [label], tmp_path)
    assert len(data["prefixes_atom_prop"]) == len(matches[0])


def test_ambiguous_hydroxyl_groups_are_not_automatically_assigned():
    mols = molecules(["OCCO", "OCCCO"])
    app = runner()
    assert auto_pattern(mols, []) == []
    assert remove_invalid_smarts(app, mols, ["O-H"]) == []


@pytest.mark.parametrize("pattern, smiles", [("O=C[H]", "CC=O"), ("N#N", "N#N"), ("[H][O]", "CCO")])
def test_explicit_valid_smarts_remain_literal_even_when_they_resemble_group_labels(pattern, smiles):
    mol = molecules([smiles])[0]
    app = runner()
    app.args.qdescp_atoms = [pattern]
    matches, _ = get_atom_matches(app, pattern, mol)
    assert matches == mol.GetSubstructMatches(Chem.MolFromSmarts(pattern))
    assert len(matches) == 1
