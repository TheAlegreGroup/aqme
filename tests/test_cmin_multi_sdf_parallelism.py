"""Independent single-record SDF files must share the optimization pool."""

import importlib
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.cmin import cmin
from aqme.utils import load_sdf

pytestmark = pytest.mark.fast


@pytest.mark.parametrize('failed', [False, True])
def test_single_record_files_overlap_and_keep_their_own_results(tmp_path, monkeypatch, failed):
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module('aqme.cmin')
    sources = []
    for index in range(4):
        mol = Chem.AddHs(Chem.MolFromSmiles('[CH3:7][OH:19]'))
        AllChem.EmbedMolecule(mol, randomSeed=index + 1)
        mol.SetIntProp('record', index)
        if index % 2:
            mol = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
            mol.SetIntProp('record', index)
        path = tmp_path / f'molecule_{index}.sdf'
        with Chem.SDWriter(str(path)) as writer:
            writer.write(mol)
        sources.append(path)
    originals = [path.read_bytes() for path in sources]
    barrier = threading.Barrier(3, timeout=10)
    submitted = []
    pools = []

    class Transport(ThreadPoolExecutor):
        def __init__(self, **kwargs):
            pools.append(kwargs['max_workers'])
            super().__init__(max_workers=kwargs['max_workers'])

        def submit(self, function, *args):
            submitted.append(args)
            return super().submit(function, *args)

    def worker(mol, name, charge, mult, constraints, *args):
        index = mol.GetIntProp('record')
        fixed = int(constraints.split()[1])
        assert mol.GetAtomWithIdx(fixed).GetAtomMapNum() == 7
        if index:
            barrier.wait()
        if failed and index == 2:
            raise RuntimeError('failed molecule 2')
        return mol, -float(index), True, f'finished {name}'

    monkeypatch.setattr(cmin, '_validate_backend_dependencies', lambda self: None)
    monkeypatch.setattr(module, '_spawn_is_safe', lambda: True)
    monkeypatch.setattr(module, '_run_famex_worker', worker)
    monkeypatch.setattr(module.concurrent.futures, 'ProcessPoolExecutor', Transport)
    result = cmin(files=[str(path) for path in sources], nprocs=3, auto_cluster=False,
                  constraints_atoms=[7], destination=str(tmp_path / 'CMIN'))
    assert result.success == (not failed)
    assert pools == [3]
    assert len(submitted) == 3  # Warm up only once across the whole batch.
    assert [path.read_bytes() for path in sources] == originals
    for index in range(4):
        output = tmp_path / 'CMIN' / f'molecule_{index}_xtb.sdf'
        if failed and index == 2:
            assert output.stat().st_size == 0
            continue
        mol, = load_sdf(output)
        assert mol.GetIntProp('record') == index
        assert float(mol.GetProp('Energy')) == -float(index)
        assert mol.GetProp('_Name') == f'molecule_{index}_xtb 1'
        assert {atom.GetAtomMapNum() for atom in mol.GetAtoms()} >= {7, 19}
