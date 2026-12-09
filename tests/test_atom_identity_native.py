"""Check real third-party indexing contracts; no model downloads are needed."""

import os
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.argument_parser import set_options
from aqme.atom_indices import atom_map_to_index, write_mapped_sdf
from aqme.cmin import cmin
from aqme.csearch.base import csearch
from aqme.csearch.utils import resolve_racerts_reacting_atoms
from aqme.qdescp import qdescp


def ethanol():
    parser = Chem.SmilesParserParams()
    parser.removeHs = False
    mol = Chem.AddHs(Chem.MolFromSmiles('C(O[H:1])C', parser))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    return mol


@pytest.mark.parametrize('selected', [1, 3, 9])
def test_published_racerts_api_accepts_first_middle_and_last_xyz_atoms(selected):
    utils = pytest.importorskip('racerts.utils')
    mol = ethanol()
    actual = resolve_racerts_reacting_atoms(SimpleNamespace(freeze=[selected]), mol, 'mol.xyz', None)
    assert utils.atom_idx_input_validation(mol, actual)
    assert actual == [selected - 1]


@pytest.mark.parametrize('frozen', [0,1,2])
def test_real_famex_ase_optimization_preserves_selected_atom(frozen):
    from ase import Atoms
    from ase.calculators.morse import MorsePotential
    from ase.optimize import BFGS
    from famex.constraints.parser import parse_constraints

    obj = cmin.__new__(cmin)
    obj.args = set_options({'constraints_atoms':[frozen]})
    obj.args.log = SimpleNamespace(write=lambda message: None)
    atoms = Atoms('H3', positions=[[0,0,0],[1.6,0,0],[0,1.8,0]])
    atoms.calc = MorsePotential(r0=0.8)
    parse_constraints(obj._build_famex_constraints(Chem.MolFromSmiles('CCC')), atoms)
    before = atoms.positions.copy()
    BFGS(atoms, logfile=None).run(fmax=0.01, steps=100)
    np.testing.assert_array_equal(atoms.positions[frozen], before[frozen])
    assert np.max(np.linalg.norm(atoms.positions - before, axis=1)) > 0.1


def test_real_ase_combined_constraints_keep_the_mapped_frozen_atom_exact():
    from ase import Atoms
    from ase.calculators.morse import MorsePotential
    from ase.optimize import BFGS
    from aqme.ase_constraints import coupled_famex_constraints
    from rdkit.Chem import rdMolTransforms

    mol = Chem.AddHs(Chem.MolFromSmiles('[CH3:7][CH2:19][CH2:31][OH:43]'))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    conf = mol.GetConformer()
    bond = rdMolTransforms.GetBondLength(conf, 0,1) + 0.03
    angle = rdMolTransforms.GetAngleDeg(conf, 0,1,2) + 2
    dihedral = rdMolTransforms.GetDihedralDeg(conf, 0,1,2,3) + 3
    app = cmin.__new__(cmin)
    app.args = set_options({'constraints_atoms':[7], 'constraints_dist':[[7,19,bond]],
                            'constraints_angle':[[7,19,31,angle]],
                            'constraints_dihedral':[[7,19,31,43,dihedral]]})
    app.args.log = SimpleNamespace(write=lambda message: None)
    atoms = Atoms([a.GetSymbol() for a in mol.GetAtoms()], positions=conf.GetPositions())
    atoms.set_constraint(coupled_famex_constraints(app._build_famex_constraints(mol)))
    atoms.calc = MorsePotential()
    before = atoms.positions.copy()
    BFGS(atoms, logfile=None, maxstep=0.02).run(fmax=0.05, steps=20)
    np.testing.assert_array_equal(atoms.positions[0], before[0])
    assert atoms.get_distance(0,1) == pytest.approx(bond, abs=1e-7)
    assert atoms.get_angle(0,1,2) == pytest.approx(angle, abs=1e-6)
    assert atoms.get_dihedral(0,1,2,3) == pytest.approx(dihedral % 360, abs=1e-6)


def test_real_racerts_csearch_keeps_numbered_hydrogen_frozen(tmp_path, monkeypatch):
    pytest.importorskip('racerts')
    monkeypatch.chdir(tmp_path)
    mol = ethanol()
    source = tmp_path / 'input.sdf'
    with Chem.SDWriter(str(source)) as writer:
        write_mapped_sdf(writer, mol)
    index = atom_map_to_index(mol)[1]
    before = np.array(mol.GetConformer().GetAtomPosition(index))
    app = csearch(input=str(source), freeze=[1], program='rdkit', name='frozen_h',
                  charge=0, mult=1, sample=1, auto_sample=False, auto_cluster=False,
                  destination=str(tmp_path / 'CSEARCH'))
    assert app.success
    outputs = list((tmp_path / 'CSEARCH').glob('*.sdf'))
    assert outputs
    for path in outputs:
        for result in Chem.SDMolSupplier(str(path), removeHs=False):
            atom = result.GetAtomWithIdx(atom_map_to_index(result)[1])
            assert atom.GetSymbol() == 'H' and atom.GetNeighbors()[0].GetSymbol() == 'O'
            np.testing.assert_allclose(result.GetConformer().GetAtomPosition(atom.GetIdx()), before, atol=5e-4)


@pytest.mark.parametrize('method', ['ptb', 2])
@pytest.mark.parametrize('position', ['original', 'first', 'last'])
@pytest.mark.parametrize('element', ['H', 'Ir'])
def test_native_xtb_numeric_and_smarts_use_the_same_array_entry(tmp_path, monkeypatch, method, position, element):
    if not shutil.which('xtb'):
        pytest.skip('Native xTB executable unavailable')
    from morfeus import XTB

    monkeypatch.chdir(tmp_path)
    mol = ethanol()
    charge = 0
    pattern = '[H][O]'
    if element == 'Ir':
        mol = Chem.MolFromSmiles('[Cl:7][Ir:1][Br:19]')
        conf = Chem.Conformer(3)
        for index in range(3):
            conf.SetAtomPosition(index, (index * 2.5, 0, 0))
        mol.AddConformer(conf)
        charge, pattern = 1, 'Ir'
    if position != 'original':
        index = atom_map_to_index(mol)[1]
        order = [i for i in range(mol.GetNumAtoms()) if i != index]
        order.insert(0 if position == 'first' else len(order), index)
        mol = Chem.RenumberAtoms(mol, order)
    with Chem.SDWriter('ethanol.sdf') as writer:
        write_mapped_sdf(writer, mol)
    index = atom_map_to_index(mol)[1]
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_STACKSIZE='1G')
    calc = XTB([a.GetSymbol() for a in mol.GetAtoms()], mol.GetConformer().GetPositions(),
               method=method, charge=charge, n_unpaired=0, env_variables=env)
    charges = calc.get_charges()
    obj = qdescp.__new__(qdescp)
    obj.args = SimpleNamespace(log=SimpleNamespace(write=lambda message: None))
    result = obj.assign_atomic_properties({'Partial charge':list(charges.values())}, 'ethanol',
                                         ['Partial charge'], ['1', pattern], structure_file='ethanol.sdf')
    assert result[f'Atom_1_{element}_Partial charge'] == charges[index + 1]
    key = '[H][O]_H_Partial charge' if element == 'H' else 'Ir_Partial charge'
    assert result[key] == charges[index + 1]


def test_real_crest_output_restores_numbered_hydrogen(tmp_path, monkeypatch):
    if not all(shutil.which(executable) for executable in ('xtb','crest','obabel')):
        pytest.skip('Native CREST/xTB/OpenBabel required')
    monkeypatch.chdir(tmp_path)
    app = csearch(smi='C(O[H:1])C', name='mapped_h', program='crest', sample=1,
                  auto_sample=False, auto_cluster=False, crest_keywords='--quick',
                  destination=str(tmp_path / 'CSEARCH'), nprocs=1)
    assert app.success
    mols = list(Chem.SDMolSupplier(str(tmp_path / 'CSEARCH/mapped_h_crest.sdf'), removeHs=False))
    assert mols
    for mol in mols:
        atom = mol.GetAtomWithIdx(atom_map_to_index(mol)[1])
        assert mol.GetNumAtoms() == 9
        assert atom.GetSymbol() == 'H' and atom.GetNeighbors()[0].GetSymbol() == 'O'


def test_native_qdescp_csv_keeps_numbered_hydrogens_and_duplicate_rows(tmp_path, monkeypatch):
    if not all(shutil.which(executable) for executable in ('xtb','obabel')):
        pytest.skip('Native xTB/OpenBabel required')
    monkeypatch.chdir(tmp_path)
    codes = ['hydrogen','duplicate','carbon_h']
    pd.DataFrame({'code_name':codes, 'SMILES':['C(O[H:1])(C)', 'C(O[H:1])(C)', 'C([H:1])(O)C']}).to_csv('input.csv', index=False)
    result = qdescp(input='input.csv', qdescp_atoms=[1], geom_opt=False, sample=1,
                    auto_sample=False, auto_cluster=False, nprocs=2)
    assert result.success
    csv = pd.read_csv(next(tmp_path.glob('*_full_input.csv')))
    assert csv['code_name'].tolist() == codes
    assert np.isfinite(csv['Atom_1_H_Partial charge']).all()
    assert csv['Atom_1_H_Partial charge'][0] == csv['Atom_1_H_Partial charge'][1]
    for code in codes:
        mol = Chem.SDMolSupplier(str(tmp_path / 'CMIN' / f'{code}_rdkit.sdf'), removeHs=False)[0]
        index = atom_map_to_index(mol)[1]
        assert mol.GetAtomWithIdx(index).GetSymbol() == 'H'
        expected_neighbor = 'C' if code == 'carbon_h' else 'O'
        assert mol.GetAtomWithIdx(index).GetNeighbors()[0].GetSymbol() == expected_neighbor
        data = json.loads((tmp_path / 'QDESCP' / f'{code}_rdkit_conf_1.json').read_text())
        assert data['Atom_1_H_Partial charge'] == data['Partial charge'][index]
