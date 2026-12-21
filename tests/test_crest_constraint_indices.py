"""Automatic bond constraints must target the same atoms after file conversion."""

import importlib
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds

from aqme.argument_parser import set_options
from aqme.csearch.crest import atompairs, create_xcontrol, get_constraint, nci_ts_mol


def bond_pairs(mol):
    return {frozenset((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())) for bond in mol.GetBonds()}


@pytest.mark.parametrize('smiles', ['CO', 'C.O', '[H][H]'])
def test_automatic_bonds_are_converted_to_external_indices_once(tmp_path, monkeypatch, smiles):
    monkeypatch.chdir(tmp_path)
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=62609) == 0
    constraints = get_constraint(mol, [])
    assert {frozenset(row[:2]) for row in constraints} == bond_pairs(mol)
    module = importlib.import_module('aqme.csearch.crest')
    monkeypatch.setattr(module.subprocess, 'run', lambda *args, **kwargs: None)
    assert create_xcontrol(set_options({}), [], constraints, [], [], 'input.xyz', 'control.inp')
    entries = re.findall(r'distance: (\d+),(\d+),([^\n]+)', Path('control.inp').read_text())
    external_pairs = {frozenset((int(first) - 1, int(second) - 1)) for first, second, _ in entries}
    assert external_pairs == bond_pairs(mol)
    assert all(1 <= int(index) <= mol.GetNumAtoms() for row in entries for index in row[:2])
    assert any(mol.GetNumAtoms() in (int(row[0]), int(row[1])) for row in entries)
    for first, second, distance in entries:
        actual = np.linalg.norm(mol.GetConformer().GetAtomPosition(int(first) - 1) -
                                mol.GetConformer().GetAtomPosition(int(second) - 1))
        assert float(distance) == pytest.approx(actual, abs=0.00051)


def test_explicit_distance_overrides_the_same_automatic_bond_in_both_orientations():
    mol = Chem.AddHs(Chem.MolFromSmiles('CO'))
    assert AllChem.EmbedMolecule(mol, randomSeed=62609) == 0
    constraints = [[1, 0, 1.8]]
    combined = get_constraint(mol, constraints)
    assert len(combined) == mol.GetNumBonds()
    assert combined[0] == [1, 0, 1.8]
    assert sum(frozenset(row[:2]) == frozenset((0, 1)) for row in combined) == 1
    assert constraints == [[1, 0, 1.8]]
    assert all(mol.GetAtomWithIdx(int(row[0])).GetSymbol() == 'O' or
               mol.GetAtomWithIdx(int(row[1])).GetSymbol() == 'O'
               for row in atompairs(mol, 'O', 'H', constraints))


def test_native_xtb_preserves_nci_connectivity_before_and_after_crest_style_relaxation(tmp_path, monkeypatch):
    if shutil.which('xtb') is None:
        pytest.skip('Native xTB executable is required')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    monkeypatch.setenv('OMP_STACKSIZE', '1G')
    log = SimpleNamespace(write=lambda message: None)
    mol, *_ = nci_ts_mol(['C', 'O'], log, 62609, [], [], [], [])
    source = tmp_path / 'initial.xyz'
    Chem.MolToXYZFile(mol, str(source))
    # CREST's reference-file helper is not distributed for native Windows.
    # The input reference contains no calculated properties; xTB runs unmocked.
    if shutil.which('crest') is None:
        positions = mol.GetConformer().GetPositions() * 1.889726125
        reference = '$coord\n' + '\n'.join(
            f'{x:.14f} {y:.14f} {z:.14f} {atom.GetSymbol().lower()}'
            for atom, (x, y, z) in zip(mol.GetAtoms(), positions)) + '\n$end\n'
        Path('coord.ref').write_text(reference)
        native_run = subprocess.run

        def reference_helper(command, *args, **kwargs):
            if command[0] == 'crest' and command[-2:] == ['--constrain', '1']:
                return subprocess.CompletedProcess(command, 0)
            return native_run(command, *args, **kwargs)

        monkeypatch.setattr(subprocess, 'run', reference_helper)
    create_xcontrol(set_options({}), [], get_constraint(mol, []), [], [], str(source), 'control.inp')
    with Path('preopt.out').open('w') as stream:
        subprocess.run(['xtb', str(source), '--opt', '--input', 'control.inp', '-c', '0', '--uhf', '0', '-P', '1'],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    assert 'Atomic index is out of bounds' not in Path('preopt.out').read_text(errors='replace')
    saved = tmp_path / 'preoptimized.xyz'
    shutil.copyfile('xtbopt.xyz', saved)
    relaxation = tmp_path / 'unconstrained'
    relaxation.mkdir()
    with (relaxation / 'opt.out').open('w') as stream:
        subprocess.run(['xtb', str(saved), '--opt', '-c', '0', '--uhf', '0', '-P', '1'],
                       cwd=relaxation, stdout=stream, stderr=subprocess.STDOUT, check=True)
    for geometry in (source, saved, relaxation / 'xtbopt.xyz'):
        read_mol = Chem.MolFromXYZFile(str(geometry))
        rdDetermineBonds.DetermineBonds(read_mol, charge=0)
        assert Chem.MolToSmiles(Chem.RemoveHs(read_mol)) == 'C.O'
