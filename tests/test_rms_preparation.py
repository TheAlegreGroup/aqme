"""RMS preparation must reduce work without changing distances or geometries."""

from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.filter import compute_pairwise_rms_distances
from aqme.utils import get_conf_RMS


@pytest.mark.parametrize("heavy", [False, True])
def test_prepared_rms_distances_match_original_and_preserve_inputs(heavy):
    ensemble = Chem.AddHs(Chem.MolFromSmiles("CCCCO"))
    AllChem.EmbedMultipleConfs(ensemble, numConfs=6, randomSeed=62609)
    mols = []
    for conf in ensemble.GetConformers():
        mol = Chem.Mol(ensemble)
        mol.RemoveAllConformers()
        mol.AddConformer(Chem.Conformer(conf), assignId=True)
        mols.append(mol)
    initial = [mol.GetConformer().GetPositions().copy() for mol in mols]
    expected = [get_conf_RMS(Chem.Mol(mols[i]), mols[j], -1, -1, heavy, 100) for i in range(6) for j in range(i)]
    obj = SimpleNamespace(args=SimpleNamespace(heavyonly=heavy, nprocs=1))
    actual = compute_pairwise_rms_distances(obj, mols)
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    for mol, positions in zip(mols, initial):
        np.testing.assert_array_equal(mol.GetConformer().GetPositions(), positions)
