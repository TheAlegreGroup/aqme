"""CREST retries need valid, scoped OpenMP settings and must report failure."""

import importlib
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.argument_parser import set_options
from aqme.csearch.crest import xtb_opt_main


@pytest.mark.parametrize('retry_succeeds', [False, True])
def test_crest_retry_uses_valid_stacksize_without_changing_parent_or_bypassing_topology(tmp_path, monkeypatch, retry_succeeds):
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module('aqme.csearch.crest')
    mol = Chem.AddHs(Chem.MolFromSmiles('C'))
    assert AllChem.EmbedMolecule(mol, randomSeed=62609) == 0
    source = tmp_path / 'methane.xyz'
    Chem.MolToXYZFile(mol, str(source))
    messages = []
    obj = SimpleNamespace(args=set_options({'program': 'crest', 'nprocs': 1, 'cregen': False,
                                           'auto_cluster': False, 'destination': str(tmp_path / 'CSEARCH')}))
    obj.args.w_dir_main = tmp_path
    obj.args.log = SimpleNamespace(write=messages.append)
    attempts = []

    def run(command, output, **kwargs):
        output = Path(output)
        assert output.is_absolute()
        output.write_text('native diagnostic\n')
        if command[0] == 'xtb':
            shutil.copyfile(command[1], 'xtbopt.xyz')
        elif command[0] == 'crest':
            environment = kwargs.get('env', dict(os.environ))
            attempts.append((command, environment['OMP_STACKSIZE']))
            if retry_succeeds and len(attempts) == 2:
                # The converter is stubbed below; this only signals native success.
                shutil.copyfile(command[1], 'crest_best.xyz')
                shutil.copyfile(command[1], 'crest_conformers.xyz')
            else:
                raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(module, 'run_command', run)
    # After a successful retry, stop before ensemble conversion. The output
    # converter is independent of recovery and would require native OpenBabel.
    if retry_succeeds:
        def finish_after_success(*args):
            raise RuntimeError('sampling succeeded; converter reached')
        monkeypatch.setattr(module, 'xyzall_2_xyz', finish_after_success)
        with pytest.raises(RuntimeError, match='converter reached'):
            xtb_opt_main('methane', obj, 0, 1, 'C', [], [], [], [], 'crest', [], 1, mol=mol)
    else:
        result = xtb_opt_main('methane', obj, 0, 1, 'C', [], [], [], [], 'crest', [], 1, mol=mol)
        assert result == -1
        assert Path.cwd() == tmp_path
        assert not (tmp_path / 'CSEARCH' / 'methane.sdf').exists()
    assert [stack for _, stack in attempts] == ['1G', '4G']
    assert os.environ['OMP_STACKSIZE'] == '1G'
    assert all('--noreftopo' not in command for command, _ in attempts)
    assert any('native diagnostic' in message for message in messages)
    assert all('4GB' not in message for message in messages)
