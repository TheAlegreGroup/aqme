"""One failed molecule must not prevent successful rows receiving descriptors."""

import importlib
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from aqme.qdescp import qdescp
from aqme.utils import load_sdf

pytestmark = pytest.mark.fast


@pytest.mark.parametrize('mapped', [False,True])
@pytest.mark.parametrize('optimize', [False,True])
@pytest.mark.parametrize('debug', [False,True])
@pytest.mark.parametrize('failure', ['no_conformers','no_descriptors','invalid_energy','backend_error'])
def test_failed_molecule_is_excluded_while_remaining_rows_finish(tmp_path, monkeypatch, capsys,
                                                               mapped, optimize, debug, failure):
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module('aqme.qdescp')
    search = importlib.import_module('aqme.csearch.base')
    monkeypatch.setattr(module, 'check_dependencies', lambda *args: None)
    monkeypatch.setattr(search, 'check_dependencies', lambda *args: None)
    original_embed = search.csearch.embed_conf

    def embed(self, value, *args):
        if failure == 'no_conformers' and args[-1] == 'bad':
            return []
        return original_embed(self, value, *args)

    monkeypatch.setattr(search.csearch, 'embed_conf', embed)

    def cmin(**kwargs):
        destination = Path(kwargs['destination'])
        destination.mkdir(parents=True, exist_ok=True)
        for source in kwargs['files']:
            shutil.copyfile(source, destination / f"{Path(source).stem}_xtb.sdf")

    monkeypatch.setattr(module, 'CMIN', cmin)
    visited = []

    def descriptors(xyz, *args, **kwargs):
        name = Path(xyz).stem
        visited.append(name)
        if name.startswith('bad_'):
            if failure == 'no_descriptors':
                return {}
            if failure == 'invalid_energy':
                return {'total energy':np.nan, 'HOMO':-99.0}
            if failure == 'backend_error':
                raise RuntimeError('Controlled descriptor failure')
            pytest.fail('A molecule with no conformers must never reach descriptors')
        return {'total energy':-1.0, 'HOMO':-5.0}

    monkeypatch.setattr(module, 'calculate_morfeus_descriptors', descriptors)
    monkeypatch.setattr(module, 'get_rdkit_properties', lambda self,data,value: data)
    monkeypatch.setattr(module, 'collect_descp_lists', lambda: {
        'atom_props':[], 'mol_props':['HOMO'], 'interpret_atoms':[], 'denovo_atoms':[],
    })
    source = tmp_path / 'input.csv'
    smiles = ['C(O[H:1])C', 'CO[H:1]'] if mapped else ['CCO','CO']
    pd.DataFrame({'code_name':['bad','good'], 'SMILES':smiles, 'target':[9,2]}).to_csv(source, index=False)
    original = source.read_bytes()
    result = qdescp(input=str(source), destination=str(tmp_path / 'QDESCP'), geom_opt=optimize,
                    debug=debug, nprocs=2, sample=1, auto_sample=False, auto_cluster=False)
    assert any(name.startswith('good_') for name in visited)
    for level in ['full','denovo','interpret']:
        data = pd.read_csv(tmp_path / f'AQME-ROBERT_{level}_input.csv')
        assert data['code_name'].tolist() == ['good']
        assert data['target'].tolist() == [2]
        assert data['HOMO'].tolist() == [-5.0]
    assert len(result._find_conformer_jsons(tmp_path / 'QDESCP', 'good')) == 1
    assert not result._find_conformer_jsons(tmp_path / 'QDESCP', 'bad')
    output = capsys.readouterr().out
    assert 'bad' in output and ('no usable conformers' in output or 'Excluding rows' in output)
    assert source.read_bytes() == original
