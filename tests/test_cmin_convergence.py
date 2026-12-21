"""CMIN must only accept valid, converged backend results."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem

from aqme.cmin import EV_TO_KCAL, _run_famex_worker


@pytest.fixture
def backend_result(monkeypatch):
    mol = Chem.MolFromSmiles("CO")
    conf = Chem.Conformer(2)
    conf.SetAtomPosition(0, (0.0, 0.0, 0.0))
    conf.SetAtomPosition(1, (1.4, 0.0, 0.0))
    mol.AddConformer(conf)
    atoms = SimpleNamespace(
        get_potential_energy=lambda: -2.0,
        get_positions=lambda: np.array([[0.1, 0.0, 0.0], [1.5, 0.0, 0.0]]),
    )
    result = {"optimized_atoms": atoms, "converged": True}
    explorer = SimpleNamespace(run=lambda **kwargs: result)
    monkeypatch.setitem(sys.modules, "famex", SimpleNamespace(Explorer=lambda **kwargs: explorer))
    monkeypatch.setattr("aqme.tblite_backend.optimize", lambda *args: result)
    return mol, atoms, result


def run_worker(mol):
    return _run_famex_worker(mol, "test_conf_0", 0, 1, None, "tblite", "min", 0.05, 2)


def test_converged_result_updates_geometry_and_converts_energy(backend_result):
    mol, atoms, _ = backend_result
    result, energy, success, message = run_worker(mol)
    assert success
    assert energy == pytest.approx(-2.0 * EV_TO_KCAL)
    assert np.allclose(result.GetConformer().GetPositions(), atoms.get_positions())
    assert "Converged" in message


@pytest.mark.parametrize("convergence", [False, None, "missing"])
def test_unconverged_or_unverified_result_is_rejected(backend_result, convergence):
    mol, _, result = backend_result
    initial = mol.GetConformer().GetPositions().copy()
    if convergence == "missing":
        result.pop("converged")
    else:
        result["converged"] = convergence
    _, _, success, message = run_worker(mol)
    assert not success
    assert "did not converge" in message
    assert "test_conf_0" in message
    assert np.array_equal(mol.GetConformer().GetPositions(), initial)


@pytest.mark.parametrize("energy", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_energy_is_rejected(backend_result, energy):
    mol, atoms, _ = backend_result
    atoms.get_potential_energy = lambda: energy
    _, _, success, message = run_worker(mol)
    assert not success
    assert "non-finite energy" in message


@pytest.mark.parametrize("positions", [
    [[0.0, 0.0, 0.0]],
    [[0.0, 0.0], [1.0, 0.0]],
    [[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0]],
    [[0.0, 0.0, 0.0], [float("inf"), 0.0, 0.0]],
])
def test_invalid_coordinates_are_rejected_without_changing_geometry(backend_result, positions):
    mol, atoms, _ = backend_result
    initial = mol.GetConformer().GetPositions().copy()
    atoms.get_positions = lambda: positions
    _, _, success, message = run_worker(mol)
    assert not success
    assert "invalid atomic coordinates" in message
    assert np.array_equal(mol.GetConformer().GetPositions(), initial)
