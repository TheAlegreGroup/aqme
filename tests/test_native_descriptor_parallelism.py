"""Native xTB descriptors must agree across descriptor worker counts."""

import json
import importlib
import math
from pathlib import Path
import shutil

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.qdescp import qdescp
from aqme.atom_indices import atom_map_to_index
from aqme.utils import load_sdf


def test_native_single_sdf_descriptors_agree_with_one_and_three_workers(tmp_path, monkeypatch):
    if shutil.which("xtb") is None:
        pytest.skip("Native xTB executable is required")
    monkeypatch.chdir(tmp_path)
    mol = Chem.AddHs(Chem.MolFromSmiles("C"))
    AllChem.EmbedMultipleConfs(mol, numConfs=3, randomSeed=62609)
    source = tmp_path / "methane.sdf"
    with Chem.SDWriter(str(source)) as writer:
        for conf in mol.GetConformers():
            record = Chem.Mol(mol)
            record.RemoveAllConformers()
            record.AddConformer(Chem.Conformer(conf), assignId=True)
            writer.write(record)
    original = source.read_bytes()
    results = {}
    for workers in (1, 3):
        destination = tmp_path / f"workers-{workers}" / "QDESCP"
        calculation = qdescp(files=[str(source)], destination=str(destination), geom_opt=False,
                             boltz=False, nprocs=workers)
        assert calculation.success
        results[workers] = {file.name: json.loads(file.read_text()) for file in destination.glob("methane_conf_*.json")}
        assert len(results[workers]) == 3
    assert results[1].keys() == results[3].keys()
    for name in results[1]:
        for prop in ("total energy", "HOMO", "LUMO", "IP", "SASA"):
            assert math.isfinite(results[1][name][prop])
            np.testing.assert_allclose(results[1][name][prop], results[3][name][prop], rtol=1e-8, atol=1e-8)
    assert source.read_bytes() == original


@pytest.mark.parametrize('mapped', [False, True])
def test_native_multi_sdf_optimization_and_numeric_selections(tmp_path, monkeypatch, mapped):
    if not all(shutil.which(executable) for executable in ('xtb', 'obabel')):
        pytest.skip('Native xTB and Open Babel are required')
    monkeypatch.chdir(tmp_path)
    sources = []
    for index in range(4):
        mol = Chem.AddHs(Chem.MolFromSmiles('[CH3:2][OH:1]' if mapped else 'CO'))
        AllChem.EmbedMolecule(mol, randomSeed=index + 1)
        source = tmp_path / f'molecule_{index}.sdf'
        with Chem.SDWriter(str(source)) as writer:
            writer.write(mol)
        sources.append(source)
    originals = [source.read_bytes() for source in sources]
    module = importlib.import_module('aqme.cmin')
    executor = module.concurrent.futures.ProcessPoolExecutor
    pools, submitted = [], []

    class Pool(executor):
        def __init__(self, **kwargs):
            pools.append(kwargs['max_workers'])
            super().__init__(**kwargs)

        def submit(self, function, *args, **kwargs):
            submitted.append(args[1])
            return super().submit(function, *args, **kwargs)

    monkeypatch.setattr(module, '_spawn_is_safe', lambda: True)
    monkeypatch.setattr(module.concurrent.futures, 'ProcessPoolExecutor', Pool)
    results = {}
    for workers in (1, 3):
        destination = tmp_path / f'workers-{workers}' / 'QDESCP'
        calculation = qdescp(files=[str(source) for source in sources], destination=str(destination),
                             qdescp_atoms=['1', '2'], nprocs=workers, auto_cluster=False)
        assert calculation.success
        results[workers] = {file.name: json.loads(file.read_text())
                            for file in destination.glob('molecule_*_conf_*.json')}
        assert len(results[workers]) == 4
        for file in (destination.parent / 'CMIN').glob('*.sdf'):
            mol, = load_sdf(file)
            mapping = atom_map_to_index(mol)
            if mapped:
                assert mapping[1] == 1 and mapping[2] == 0
            else:
                assert mapping[1] == 0 and mapping[2] == 1
    assert pools == [3]
    assert len(submitted) == 3
    assert [source.read_bytes() for source in sources] == originals
    assert results[1].keys() == results[3].keys()
    for name in results[1]:
        for label, element in ((1, 'O' if mapped else 'C'), (2, 'C' if mapped else 'O')):
            prop = f'Atom_{label}_{element}_Partial charge'
            assert math.isfinite(results[1][name][prop])
            index = (2 - label) if mapped else (label - 1)
            assert results[1][name][prop] == results[1][name]['Partial charge'][index]
            assert results[1][name][prop] == pytest.approx(results[3][name][prop], abs=1e-8)
