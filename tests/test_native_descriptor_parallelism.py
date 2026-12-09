"""Native xTB descriptors must agree across descriptor worker counts."""

import json
import math
from pathlib import Path
import shutil

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.qdescp import qdescp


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
