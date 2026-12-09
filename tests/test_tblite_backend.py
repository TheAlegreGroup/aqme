"""Failure safety and electronic-state contracts of direct ASE/TBLITE calls."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.morse import MorsePotential

from aqme import tblite_backend


@pytest.mark.parametrize("charge, mult", [(0, 1), (-1, 2), (1, 2), (2, 3)])
def test_calculator_receives_explicit_charge_and_multiplicity(charge, mult):
    calculator = tblite_backend.create_calculator(charge, mult)
    assert calculator.parameters["charge"] == charge
    assert calculator.parameters["multiplicity"] == mult
    assert calculator.parameters["method"] == "GFN2-xTB"
    assert calculator.parameters["accuracy"] == 1.0
    assert calculator.parameters["electronic_temperature"] == 300.0
    assert calculator.parameters["max_iterations"] == 250
    assert calculator.parameters["cache_api"] is True
    assert calculator.parameters["verbosity"] == 0


def test_unconverged_minimum_is_not_reported_as_success(monkeypatch):
    monkeypatch.setattr(tblite_backend, "create_calculator", lambda *args: MorsePotential(r0=0.8))
    atoms = Atoms("H2", positions=[[0, 0, 0], [1.1, 0, 0]])
    before = atoms.positions.copy()
    result = tblite_backend.optimize(atoms, 0, 1, None, "minima", 0.01, 0)
    assert result["converged"] is False
    np.testing.assert_array_equal(atoms.positions, before)


def test_failing_hessian_displacement_restores_input_geometry(monkeypatch):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]])
    before = atoms.positions.copy()

    def failure():
        assert not np.array_equal(atoms.positions, before)
        raise RuntimeError("SCC failed at a displaced geometry")

    monkeypatch.setattr(atoms, "get_forces", failure)
    with pytest.raises(RuntimeError, match="SCC failed"):
        tblite_backend.numerical_hessian(atoms)
    np.testing.assert_array_equal(atoms.positions, before)


def test_frequency_analysis_does_not_move_a_nonstationary_geometry(monkeypatch):
    atoms = Atoms("H2", positions=[[0, 0, 0], [1.1, 0, 0]])
    before = atoms.positions.copy()
    monkeypatch.setattr(tblite_backend, "create_calculator", lambda *args: MorsePotential(r0=0.8))
    frequencies, modes = tblite_backend.calculate_frequencies(atoms, 0, 1)
    assert frequencies.shape == (1,)
    assert modes.shape == (6, 1)
    assert np.isfinite(frequencies).all()
    np.testing.assert_array_equal(atoms.positions, before)


def test_famex_citation_remains_for_ml_backends():
    from types import SimpleNamespace
    from aqme.cmin import cmin
    messages = []
    obj = cmin.__new__(cmin)
    obj.args = SimpleNamespace(program="mace", log=SimpleNamespace(write=messages.append))
    obj._log_famex_citation()
    obj._log_famex_citation()
    assert len(messages) == 1 and "Please cite FAMEX" in messages[0]


@pytest.mark.parametrize("direction", [[0, 0, 1], [1, 2, 3], [1, 1, 0]])
def test_linear_rigid_body_projection_preserves_bond_stretch(direction):
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    atoms = Atoms("H2", positions=[-0.4 * direction, 0.4 * direction])
    basis = tblite_backend.translation_rotation_basis(atoms)
    # A linear molecule has three translations and only two rotations.
    assert basis.shape == (6, 5)
    # SVD roundoff varies across LAPACK builds (CI observed ~1.3e-14).
    # This still easily detects projecting out any of the physical stretch.
    np.testing.assert_allclose(basis.T @ basis, np.eye(5), rtol=0, atol=1e-12)
    stretch = np.concatenate([-direction, direction])
    np.testing.assert_allclose(basis.T @ stretch, 0, rtol=0, atol=1e-12)
    # The Hessian of a harmonic bond must retain its restoring curvature.
    hessian = np.outer(stretch, stretch)
    np.testing.assert_allclose(tblite_backend.project_hessian(hessian, basis), hessian, rtol=0, atol=1e-12)
