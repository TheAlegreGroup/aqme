"""Per-record electronic states must remain aligned through format conversion."""

import importlib
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.argument_parser import set_options
from aqme.charge import resolve_charge_mult, write_xyz_with_state, xyz_frame_states
from aqme.cmin import cmin
from aqme.qdescp import qdescp
from aqme.qprep import qprep
from aqme.utils import load_sdf, mol_from_sdf_or_mol_or_mol2


pytestmark = pytest.mark.fast
OVERRIDES = [(None,None),(0,None),(None,1),(0,1),(-1,2)]
STATES = [(2,3),(0,1),(-1,2)]


@pytest.mark.parametrize('override', OVERRIDES)
@pytest.mark.parametrize('module', ['cmin','qprep','qdescp'])
def test_xyz_frame_states_stay_paired_after_real_conversion(tmp_path, monkeypatch, override, module):
    monkeypatch.chdir(tmp_path)
    value = Chem.AddHs(Chem.MolFromSmiles('CO'))
    assert AllChem.EmbedMolecule(value,randomSeed=7) == 0
    blocks = []
    for charge,mult in STATES:
        block = tmp_path / 'block.xyz'
        write_xyz_with_state(value,block,charge,mult)
        blocks.append(block.read_text())
    source = tmp_path / 'frames.xyz'
    source.write_text(''.join(blocks))
    original = source.read_bytes()
    args = set_options({'charge':override[0],'mult':override[1]})
    args.w_dir_main = tmp_path
    if module == 'cmin':
        converted = tmp_path / 'converted'
        converted.mkdir()
        monkeypatch.setattr(importlib.import_module('aqme.cmin').tempfile,'mkdtemp',lambda: str(converted))
        app = cmin.__new__(cmin)
        app.args = args
        states = [resolve_charge_mult(mol=record) for record in load_sdf(app._prepare_xyz_inputs([str(source)])[0])]
    elif module == 'qprep':
        app = qprep.__new__(qprep)
        app.args = args
        states = [resolve_charge_mult(mol=load_sdf(path)[0])
                  for path in sorted(app._convert_xyz_to_sdf(str(source),'frames'))]
    else:
        app = qdescp.__new__(qdescp)
        app.args = args
        files,charges,mults = app._get_conformer_data(str(source),'frames','xyz')
        assert len(files) == len(STATES)
        states = list(zip(charges,mults))
    expected = [tuple(user if user is not None else inherited for user,inherited in zip(override,state))
                for state in STATES]
    assert states == expected
    assert source.read_bytes() == original


@pytest.mark.parametrize('mapped', [False,True])
@pytest.mark.parametrize('override', OVERRIDES)
def test_csearch_sdf_missing_fields_do_not_borrow_state_from_other_records(tmp_path, mapped, override):
    source = tmp_path / 'states.sdf'
    with Chem.SDWriter(str(source)) as writer:
        for index in range(3):
            value = Chem.MolFromSmiles('[NH4+:7]' if mapped else '[NH4+]')
            if index != 1:
                value.SetProp('Real charge','2.0')
            if index != 2:
                value.SetProp('Mult','3.0')
            writer.write(value)
    args = set_options({'charge':override[0],'mult':override[1]})
    _,charges,mults,_ = mol_from_sdf_or_mol_or_mol2(str(source),'csearch',args)
    expected = [tuple(user if user is not None else inherited for user,inherited in zip(override,state))
                for state in [(2,3),(1,3),(2,1)]]
    assert list(zip(charges,mults)) == expected


@pytest.mark.parametrize('contents', ['1\n','2\ncharge=1 mult=2\nH 0 0 0\n','0\ncomment\n'])
def test_truncated_xyz_cannot_shift_electronic_state_alignment(tmp_path, contents):
    source = tmp_path / 'invalid.xyz'
    source.write_text(contents)
    with pytest.raises(ValueError):
        xyz_frame_states(source)
