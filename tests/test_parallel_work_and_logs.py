"""Independent RMS work may run in blocks while job logs remain ordered."""

import importlib
from types import SimpleNamespace
import time
import json

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.csearch import csearch
from aqme.filter import compute_pairwise_rms_distances
from aqme.utils import Logger
from aqme.utils import read_file
from aqme.qcorr_utils import _build_fullcheck_dataframe


@pytest.mark.parametrize("fails", [False, True])
def test_parallel_csearch_emits_complete_job_sections_in_input_order(tmp_path, monkeypatch, capsys, fails):
    obj = csearch.__new__(csearch)
    obj.success = True
    log = Logger(tmp_path / "ordered", "log")
    obj.args = SimpleNamespace(nprocs=2, log=log)

    def job(data, *args):
        name = data[0]
        log.write(f"start {name}")
        if name == "slow":
            time.sleep(0.03)
        log.write(f"end {name}")
        if fails and name == "fast":
            raise RuntimeError("failed fast job")

    monkeypatch.setattr(obj, "compute_confs", job)
    obj._run_parallel_jobs([("slow",), ("fast",)], SimpleNamespace())
    log.finalize()
    output = capsys.readouterr().out
    assert output.index("start slow") < output.index("end slow") < output.index("start fast") < output.index("end fast")
    assert (not obj.success) == fails
    assert "start slow" in (tmp_path / "ordered_log.dat").read_text()


def conformers():
    ensemble = Chem.AddHs(Chem.MolFromSmiles("CCCCO"))
    AllChem.EmbedMultipleConfs(ensemble, numConfs=18, randomSeed=62609)
    result = []
    for conf in ensemble.GetConformers():
        mol = Chem.Mol(ensemble)
        mol.RemoveAllConformers()
        mol.AddConformer(Chem.Conformer(conf), assignId=True)
        result.append(mol)
    return result


def test_rms_pool_loads_molecules_once_and_returns_ordered_blocks(monkeypatch):
    module = importlib.import_module("aqme.filter")
    mols = conformers()
    initial = [mol.GetConformer().GetPositions().copy() for mol in mols]
    serial = compute_pairwise_rms_distances(SimpleNamespace(args=SimpleNamespace(nprocs=1, heavyonly=True)), mols)
    received = []

    class Pool:
        def __init__(self, processes, initializer, initargs):
            assert processes == 2
            assert len(initargs[0]) == len(mols)
            assert all(isinstance(data, bytes) for data in initargs[0])
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, function, blocks):
            received.extend(blocks)
            assert all(len(block) <= 128 for block in blocks)
            assert all(isinstance(index, int) for block in blocks for pair in block for index in pair)
            return [function(block) for block in blocks]

    monkeypatch.setattr(module, "MIN_PAIRS_FOR_POOL", 1)
    monkeypatch.setattr(module.multiprocessing, "get_start_method", lambda: "fork")
    monkeypatch.setattr(module.multiprocessing, "Pool", Pool)
    parallel = compute_pairwise_rms_distances(SimpleNamespace(args=SimpleNamespace(nprocs=2, heavyonly=True)), mols)
    np.testing.assert_allclose(parallel, serial, atol=1e-10)
    assert len(received) == 2
    for mol, positions in zip(mols, initial):
        np.testing.assert_array_equal(mol.GetConformer().GetPositions(), positions)


def test_single_cpu_never_starts_an_rms_process_pool(monkeypatch):
    module = importlib.import_module("aqme.filter")
    monkeypatch.setattr(module, "MIN_PAIRS_FOR_POOL", 1)
    monkeypatch.setattr(module.multiprocessing, "Pool", lambda **kwargs: pytest.fail("One CPU must stay serial"))
    mols = conformers()
    assert len(compute_pairwise_rms_distances(SimpleNamespace(args=SimpleNamespace(nprocs=1, heavyonly=True)), mols)) == 153


@pytest.mark.parametrize("method", ["spawn", "forkserver"])
def test_non_fork_start_methods_keep_small_rms_work_local(monkeypatch, method):
    module = importlib.import_module("aqme.filter")
    monkeypatch.setattr(module, "MIN_PAIRS_FOR_POOL", 1)
    monkeypatch.setattr(module.multiprocessing, "get_start_method", lambda: method)
    monkeypatch.setattr(module.multiprocessing, "Pool", lambda **kwargs: pytest.fail("Pool startup would dominate this workload"))
    assert len(compute_pairwise_rms_distances(SimpleNamespace(args=SimpleNamespace(nprocs=2, heavyonly=True)), conformers())) == 153


def test_file_reads_do_not_change_process_directory(tmp_path, monkeypatch):
    module = importlib.import_module("aqme.utils")
    source = tmp_path / "input.log"
    source.write_text("correct output\n")
    monkeypatch.setattr(module.os, "chdir", lambda path: pytest.fail("File reads must not change global cwd"))
    assert read_file(tmp_path, tmp_path, "input.log") == ["correct output\n"]


def test_qcorr_metadata_table_keeps_input_order_and_values(tmp_path):
    metadata = {"QM program": "Gaussian 16", "solvation": "gas_phase", "dispersion model": "none",
                "grid type": "fine", "functional": "HF", "basis set": "STO-3G"}
    files = []
    for name in ("b.v2", "a.v1"):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"metadata": metadata}))
        files.append(str(path))
    table = _build_fullcheck_dataframe(files)
    assert table["file"].tolist() == ["b.v2", "a.v1"]
    assert table["level_of_theory"].tolist() == ["HF/STO-3G", "HF/STO-3G"]
