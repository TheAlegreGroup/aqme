"""XYZ row identities and per-frame states must survive numeric selections."""

import importlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.argument_parser import set_options
from aqme.atom_indices import align_conformer_atoms, atom_map_to_index
from aqme.charge import resolve_charge_mult
from aqme.qdescp import qdescp
from aqme.utils import load_sdf

pytestmark = pytest.mark.fast


@pytest.fixture
def xyz_input(tmp_path, monkeypatch):
    module = importlib.import_module('aqme.qdescp')
    mols, blocks = [], []
    states = [(0, 1), (1, 2)]
    for seed, (charge, mult) in enumerate(states, start=1):
        mol = Chem.AddHs(Chem.MolFromSmiles('CO'))
        AllChem.EmbedMolecule(mol, randomSeed=seed)
        # Include an explicit H as the first coordinate, rather than assuming
        # that user-facing indices enumerate only heavy atoms.
        mol = Chem.RenumberAtoms(mol, [5, 1, 0, 2, 3, 4])
        rows = Chem.MolToXYZBlock(mol, precision=10).splitlines()
        rows[1] = f'AQME charge={charge} mult={mult}'
        blocks.append('\n'.join(rows) + '\n')
        mols.append(mol)
    source = tmp_path / 'input with spaces.XYZ'
    source.write_text(''.join(blocks))
    sibling = source.with_suffix('.sdf')
    sibling.write_text('existing user SDF')
    messages = []
    obj = qdescp.__new__(qdescp)
    obj.args = set_options({'program': 'xtb', 'qdescp_atoms': ['1', '2', '6']})
    obj.args.log = SimpleNamespace(write=messages.append, finalize=lambda: None)

    def convert(command, **kwargs):
        assert command[:4] == ['obabel', '-ixyz', str(source), '-osdf']
        with Chem.SDWriter(command[-1][2:]) as writer:
            for mol in mols:
                writer.write(mol)

    monkeypatch.setattr(module.subprocess, 'run', convert)
    return SimpleNamespace(obj=obj, source=source, sibling=sibling, mols=mols,
                           messages=messages, states=states, module=module)


@pytest.mark.parametrize('override', [False, True])
def test_xyz_row_numbers_keep_geometry_hydrogens_and_frame_states(xyz_input, tmp_path, override):
    case = xyz_input
    original = case.source.read_bytes()
    if override:
        case.obj.args.charge, case.obj.args.mult = -1, 3
    files = case.obj._prepare_atom_numbers([str(case.source)], tmp_path / 'private', ['1', '2', '6'])
    converted = load_sdf(files[0])
    assert len(converted) == 2
    for index, mol in enumerate(converted):
        assert atom_map_to_index(mol) == {label: label - 1 for label in range(1, 7)}
        assert mol.GetAtomWithIdx(0).GetSymbol() == 'H'
        assert resolve_charge_mult(mol=mol) == ((-1, 3) if override else case.states[index])
        np.testing.assert_allclose(mol.GetConformer().GetPositions(),
                                   case.mols[index].GetConformer().GetPositions(), atol=5.1e-5, rtol=0)
        aligned = align_conformer_atoms(converted[0], mol)
        assert atom_map_to_index(aligned) == atom_map_to_index(mol)
    values = list(range(100, 106))
    data = case.obj.assign_atomic_properties({'sentinel': values}, 'molecule', ['sentinel'],
                                            ['1', '2', '6'], structure_file=files[0])
    assert data['Atom_1_H_sentinel'] == 100
    assert data['Atom_2_O_sentinel'] == 101
    assert data['Atom_6_H_sentinel'] == 105
    assert case.source.read_bytes() == original
    assert case.sibling.read_text() == 'existing user SDF'


@pytest.mark.parametrize('number', ['0', '7'])
def test_xyz_invalid_positions_stop_before_optimization(xyz_input, tmp_path, number):
    with pytest.raises(SystemExit):
        xyz_input.obj._prepare_atom_numbers([str(xyz_input.source)], tmp_path / 'private', [number])
    assert 'outside the one-based atom range 1..6' in ''.join(xyz_input.messages)


@pytest.mark.parametrize('failure', ['missing_frame', 'different_elements', 'swapped_hydrogens'])
def test_xyz_conversion_cannot_change_frame_count_or_atom_identity(xyz_input, tmp_path, failure):
    case = xyz_input
    if failure == 'missing_frame':
        case.mols.pop()
    else:
        order = list(range(6))
        left, right = (0, 1) if failure == 'different_elements' else (0, 5)
        order[left], order[right] = order[right], order[left]
        case.mols[1] = Chem.RenumberAtoms(case.mols[1], order)
    with pytest.raises(SystemExit):
        case.obj._prepare_atom_numbers([str(case.source)], tmp_path / 'private', ['1', '2'])
    assert 'Could not convert numbered XYZ input' in ''.join(case.messages)


@pytest.mark.parametrize('geom_opt', [False, True])
def test_xyz_workflow_prepares_numbers_before_both_stages(xyz_input, tmp_path, monkeypatch, geom_opt):
    case = xyz_input
    case.obj.args.geom_opt = geom_opt
    visited = []

    def check_inputs(files, destination, *args):
        path, = map(Path, files)
        assert path.suffix == '.sdf' and path.parent != case.source.parent
        mols = load_sdf(path)
        assert len(mols) == 2
        assert [resolve_charge_mult(mol=mol) for mol in mols] == case.states
        assert all(atom_map_to_index(mol)[6] == 5 for mol in mols)
        visited.append(path)
        return files

    monkeypatch.setattr(case.obj, 'initial_xtb_check', lambda: [str(case.source)])
    monkeypatch.setattr(case.obj, '_run_qdescp_cmin', check_inputs)
    monkeypatch.setattr(case.obj, 'qdescp_descriptor_workflow', check_inputs)
    case.obj.qdescp_xtb_workflow(tmp_path / 'boltz', tmp_path / 'QDESCP', ['1', '2', '6'])
    assert len(visited) == 1 + int(geom_opt)
    assert all(not path.exists() for path in visited)


def test_xyz_element_only_selection_does_not_change_input_preparation(xyz_input, tmp_path, monkeypatch):
    monkeypatch.setattr(xyz_input.obj, '_load_xyz_for_atom_numbers',
                        lambda *args: pytest.fail('Element selections do not require numeric identities'))
    files = [str(xyz_input.source)]
    assert xyz_input.obj._prepare_atom_numbers(files, tmp_path / 'private', ['Ir']) == files


def test_numbered_xyz_retains_true_stereochemistry(tmp_path, monkeypatch):
    module = importlib.import_module('aqme.qdescp')
    mol = Chem.AddHs(Chem.MolFromSmiles('F[C@H](Cl)Br'))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    opposite = Chem.Mol(mol)
    positions = opposite.GetConformer()
    for index in range(opposite.GetNumAtoms()):
        position = positions.GetAtomPosition(index)
        positions.SetAtomPosition(index, (-position.x, position.y, position.z))
    # Infer stereo from each geometry, as the real XYZ converter does.
    Chem.AssignAtomChiralTagsFromStructure(opposite, replaceExistingTags=True)
    source = tmp_path / 'opposite.xyz'
    source.write_text(Chem.MolToXYZBlock(mol) + Chem.MolToXYZBlock(opposite))

    def convert(command, **kwargs):
        with Chem.SDWriter(command[-1][2:]) as writer:
            writer.write(mol)
            writer.write(opposite)

    monkeypatch.setattr(module.subprocess, 'run', convert)
    obj = qdescp.__new__(qdescp)
    obj.args = set_options({})
    obj.args.log = SimpleNamespace(write=lambda message: None, finalize=lambda: None)
    file, = obj._prepare_atom_numbers([str(source)], tmp_path / 'private', ['1'])
    first, second = load_sdf(file)
    with pytest.raises(ValueError, match='stereochemistry'):
        align_conformer_atoms(first, second)


def test_numbered_atom_alignment_scales_with_equivalent_hydrogens():
    # A separate process bounds the regression: checking maps only after a
    # complete graph match can enumerate enormous numbers of equivalent Hs.
    script = '''
from rdkit import Chem
from aqme.atom_indices import align_conformer_atoms, atom_map_to_index
mol = Chem.AddHs(Chem.MolFromSmiles('CC(C)(C)CCC(C)(C)CCC(C)(C)C'))
for atom in mol.GetAtoms():
    atom.SetAtomMapNum(atom.GetIdx() + 1)
mol.SetProp('AQME_NUMBERED_SMILES', Chem.MolToSmiles(mol))
target = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
aligned = align_conformer_atoms(mol, target)
assert atom_map_to_index(aligned) == atom_map_to_index(mol)
'''
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
