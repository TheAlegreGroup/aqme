"""SDF atom numbers are stable without inventing identities for SMILES."""

from types import SimpleNamespace
import importlib

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.argument_parser import set_options
from aqme.qdescp import qdescp
from aqme.qdescp_utils import validate_atom_mapping_consistency, extract_smiles_from_file
from aqme.utils import load_sdf

pytestmark = pytest.mark.fast


def runner():
    obj = qdescp.__new__(qdescp)
    obj.args = set_options({'qdescp_atoms': ['1', '2']})
    obj.args.log = SimpleNamespace(write=lambda message: None, finalize=lambda: None)
    return obj


def source_file(tmp_path, smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    path = tmp_path / 'molecule.sdf'
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)
    return path


@pytest.mark.parametrize('smiles', ['CO', '[CH3:2][OH:1]'])
def test_numbers_select_sdf_positions_or_existing_maps(tmp_path, smiles):
    obj = runner()
    source = source_file(tmp_path, smiles)
    original = source.read_bytes()
    files = obj._prepare_sdf_atom_numbers([str(source)], tmp_path / 'private', ['1', '2'])
    assert validate_atom_mapping_consistency(files, {1, 2}, extract_smiles_from_file, obj.args.log)
    mol, = load_sdf(files[0])
    values = list(range(100, 100 + mol.GetNumAtoms()))
    data = obj.assign_atomic_properties({'sentinel': values}, 'molecule', ['sentinel'],
                                       ['1', '2'], structure_file=files[0])
    indices = {atom.GetAtomMapNum(): atom.GetIdx() for atom in mol.GetAtoms()}
    for number in (1, 2):
        atom = mol.GetAtomWithIdx(indices[number])
        assert data[f'Atom_{number}_{atom.GetSymbol()}_sentinel'] == values[indices[number]]
    if smiles == 'CO':
        assert indices[1] == 0 and indices[2] == 1
        assert files != [str(source)]
    else:
        assert indices[1] == 1 and indices[2] == 0
        assert files == [str(source)]
    assert source.read_bytes() == original


def test_partial_maps_never_fall_back_to_sdf_positions(tmp_path):
    obj = runner()
    source = source_file(tmp_path, '[CH3:1]O')
    files = obj._prepare_sdf_atom_numbers([str(source)], tmp_path / 'private', ['1', '2'])
    assert files == [str(source)]
    assert not validate_atom_mapping_consistency(files, {1, 2}, extract_smiles_from_file, obj.args.log)


@pytest.mark.parametrize('number', ['0', '999'])
def test_out_of_range_sdf_numbers_fail_before_optimization(tmp_path, number):
    obj = runner()
    source = source_file(tmp_path, 'CO')
    with pytest.raises(SystemExit):
        obj._prepare_sdf_atom_numbers([str(source)], tmp_path / 'private', [number])


def test_unlabeled_csv_smiles_still_require_explicit_maps(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module('aqme.qdescp')
    base = importlib.import_module('aqme.csearch.base')
    monkeypatch.setattr(module, 'check_dependencies', lambda *args: None)
    monkeypatch.setattr(base, 'check_dependencies', lambda *args: None)
    source = tmp_path / 'input.csv'
    source.write_text('code_name,SMILES\nmolecule,CO\n')
    with pytest.raises(SystemExit):
        qdescp(input=str(source), qdescp_atoms=['1', '2'], geom_opt=False,
               nprocs=1, sample=1, auto_sample=False, auto_cluster=False)
    assert 'Atom number 1 is not found in the mapped atoms' in capsys.readouterr().out
