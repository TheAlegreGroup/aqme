"""Verify electronic states against real native backends and CLI entry points."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.atom_indices import write_mapped_sdf
from aqme.charge import resolve_charge_mult, store_charge_mult
from aqme.qdescp import qdescp
from aqme.qprep import qprep
from aqme.utils import load_sdf, read_xyz_charge_mult


@pytest.mark.parametrize('mapped', [False,True])
@pytest.mark.parametrize('override', [(None,None),(0,1),(None,1)])
def test_native_qdescp_effective_state_matches_actual_xtb_charge(tmp_path, monkeypatch, mapped, override):
    if not all(shutil.which(executable) for executable in ['xtb','obabel']):
        pytest.skip('Native xTB/OpenBabel required')
    monkeypatch.chdir(tmp_path)
    value = Chem.AddHs(Chem.MolFromSmiles('[CH3:7][CH2:19][OH:31]' if mapped else 'CCO'))
    assert AllChem.EmbedMolecule(value, randomSeed=7) == 0
    store_charge_mult(value,2,3)
    source = tmp_path / 'molecule.sdf'
    with Chem.SDWriter(str(source)) as writer:
        write_mapped_sdf(writer,value)
    app = qdescp(files=str(source), charge=override[0],mult=override[1], geom_opt=False,nprocs=1)
    assert app.success
    state = (2 if override[0] is None else override[0],3 if override[1] is None else override[1])
    data = json.loads((tmp_path / 'QDESCP/molecule_conf_1.json').read_text())
    assert (data['charge'],data['mult']) == state
    # A metadata-only fix cannot pass: xTB's actual Mulliken charges must sum
    # to the requested total molecular charge.
    assert sum(data['Partial charge']) == pytest.approx(state[0],abs=1e-4)
    assert read_xyz_charge_mult(tmp_path / 'QDESCP/molecule_conf_1.xyz') == state
    for path in [tmp_path/'CMIN/molecule.sdf',tmp_path/'CMIN/All_confs/molecule_all_confs.sdf']:
        assert resolve_charge_mult(mol=load_sdf(path)[0]) == state
    averaged = json.loads((tmp_path / 'QDESCP/boltz/molecule_boltz.json').read_text())
    assert (averaged['charge'],averaged['mult']) == state


@pytest.mark.parametrize('mapped', [False,True])
def test_real_cli_qdescp_zero_charge_singlet_override_reaches_xtb(tmp_path, monkeypatch, mapped):
    if not all(shutil.which(executable) for executable in ['xtb','obabel']):
        pytest.skip('Native xTB/OpenBabel required')
    monkeypatch.chdir(tmp_path)
    value = Chem.AddHs(Chem.MolFromSmiles('[CH3:7][OH:19]' if mapped else 'CO'))
    assert AllChem.EmbedMolecule(value,randomSeed=7) == 0
    store_charge_mult(value,2,3)
    source = tmp_path / 'molecule.sdf'
    with Chem.SDWriter(str(source)) as writer:
        write_mapped_sdf(writer,value)
    result = subprocess.run([sys.executable,'-m','aqme','--qdescp','--files',str(source),
                             '--charge','0','--mult','1','--geom_opt','False','--nprocs','1'],
                            cwd=tmp_path,capture_output=True,text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads((tmp_path / 'QDESCP/molecule_conf_1.json').read_text())
    assert (data['charge'],data['mult']) == (0,1)
    assert sum(data['Partial charge']) == pytest.approx(0,abs=1e-4)


@pytest.mark.parametrize('mapped', [False,True])
def test_real_cli_cmin_override_is_kept_by_qprep(tmp_path, monkeypatch, mapped):
    if not all(shutil.which(executable) for executable in ['xtb','obabel']):
        pytest.skip('Native xTB/OpenBabel required')
    pytest.importorskip('molsymm')
    monkeypatch.chdir(tmp_path)
    value = Chem.MolFromSmiles('[H:7][H:19]' if mapped else '[H][H]')
    conf = Chem.Conformer(2)
    conf.SetAtomPosition(0,(0,0,0))
    conf.SetAtomPosition(1,(0.9,0,0))
    value.AddConformer(conf)
    store_charge_mult(value,0,1)
    source = tmp_path / 'dihydrogen.sdf'
    with Chem.SDWriter(str(source)) as writer:
        write_mapped_sdf(writer,value)
    process = subprocess.run([sys.executable,'-m','aqme','--cmin','--files',str(source),
                              '--program','xtb','--charge','1','--mult','2','--nprocs','1',
                              '--auto_cluster','False'],cwd=tmp_path,capture_output=True,text=True)
    assert process.returncode == 0, process.stdout + process.stderr
    optimized = tmp_path / 'CMIN/dihydrogen.sdf'
    for record in load_sdf(optimized):
        assert resolve_charge_mult(mol=record) == (1,2)
    app = qprep(files=str(optimized), program='gaussian',qm_input='HF STO-3G',
                destination=str(tmp_path / 'QCALC'))
    assert '1 2' in next((tmp_path / 'QCALC').glob('*.com')).read_text().splitlines()
