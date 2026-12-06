"""Preserve electronic states even when XYZ geometries have nonstandard bonds."""

import importlib
from pathlib import Path
import shutil

import numpy as np
import pytest
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.charge import resolve_charge_mult, xyz_frame_states
from aqme.cmin import cmin
from aqme.qprep import qprep


pytestmark = pytest.mark.fast
FIXTURES = Path(__file__).resolve().parents[1] / 'Example_workflows/QPREP_generating_input_files/xyz_files'


@pytest.mark.parametrize('override', [(None,None),(0,None),(None,1),(0,1),(-1,2)])
@pytest.mark.parametrize('source_name', ['Int-I.xyz','Int-I_charged.xyz'])
@pytest.mark.parametrize('module', ['cmin','qprep'])
def test_nonstandard_xyz_valence_keeps_geometry_and_each_frames_state(tmp_path, monkeypatch, override, source_name, module):
    source = tmp_path / source_name
    shutil.copyfile(FIXTURES / source_name,source)
    original = source.read_bytes()
    inherited = xyz_frame_states(source)
    expected = [tuple(user if user is not None else state for user,state in zip(override,values))
                for values in inherited]
    monkeypatch.chdir(tmp_path)
    if module == 'cmin':
        converted = tmp_path / 'converted'
        converted.mkdir()
        monkeypatch.setattr(importlib.import_module('aqme.cmin').tempfile,'mkdtemp',lambda: str(converted))
        app = cmin.__new__(cmin)
        app.args = set_options({'charge':override[0],'mult':override[1]})
        path = app._prepare_xyz_inputs([str(source)])[0]
        records = list(Chem.SDMolSupplier(path,removeHs=False,sanitize=False))
        assert len(records) == len(expected) == 3
        assert [resolve_charge_mult(mol=value) for value in records] == expected
        atom_rows = [[(atom.GetSymbol(),list(value.GetConformer().GetAtomPosition(atom.GetIdx())))
                      for atom in value.GetAtoms()] for value in records]
    else:
        destination = tmp_path / 'QCALC'
        app = qprep(files=str(source),program='gaussian',qm_input='HF STO-3G',
                    charge=override[0],mult=override[1],destination=str(destination))
        assert app.success
        outputs = sorted(destination.glob('*.com'))
        assert len(outputs) == len(expected) == 3
        atom_rows = []
        for path,state in zip(outputs,expected):
            lines = path.read_text().splitlines()
            assert lines[6] == f'{state[0]} {state[1]}'
            atom_rows.append([(line.split()[0],list(map(float,line.split()[1:]))) for line in lines[7:] if line.strip()])
        assert not list(tmp_path.glob('*.sdf'))
    # Sanitizing the intermediate SDF drops these records (N has valence 4).
    # Keeping metadata alone is insufficient: preserve every XYZ atom row too.
    lines = original.decode().splitlines()
    cursor = 0
    for rows in atom_rows:
        count = int(lines[cursor])
        reference = [line.split() for line in lines[cursor+2:cursor+2+count]]
        assert len(rows) == count
        assert [symbol for symbol,_ in rows] == [line[0] for line in reference]
        # QPREP splits through OpenBabel XYZ (5 decimals) before SDF (4).
        # Their rounding bounds add; CMIN converts directly to SDF.
        tolerance = 5.6e-5 if module == 'qprep' else 5.1e-5
        np.testing.assert_allclose([position for _,position in rows],
                                   [[float(v) for v in line[1:]] for line in reference],atol=tolerance,rtol=0)
        cursor += count + 2
    assert source.read_bytes() == original
