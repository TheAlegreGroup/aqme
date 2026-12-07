"""Compare native geometries against the pinned, pre-migration FAMEX path.

CI requires the real reference backend: AQME_REQUIRE_TBLITE_PARITY=1 turns a
missing dependency into a failure rather than a silently skipped comparison.
No reference calculator, optimizer, geometry or electronic state is mocked.
"""

from importlib.metadata import version
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from aqme.argument_parser import set_options
from aqme.atom_indices import atom_map_to_index
from aqme.charge import resolve_charge_mult, store_charge_mult
from aqme.cmin import _build_ase_atoms, _run_famex_worker, cmin, EV_TO_KCAL
from aqme.ase_constraints import coupled_famex_constraints


@pytest.fixture(scope="module")
def reference():
    try:
        from famex import Explorer
        from famex.analysis.frequency import FrequencyAnalysis
        from famex.backends import create_calculator
    except ImportError as exc:
        if os.environ.get("AQME_REQUIRE_TBLITE_PARITY") == "1":
            pytest.fail(f"The mandatory FAMEX parity reference could not load: {exc}")
        pytest.skip(f"FAMEX parity reference unavailable: {exc}")
    assert version("famex") == "0.5.0", "Update parity baselines deliberately when changing the reference"
    return SimpleNamespace(Explorer=Explorer, FrequencyAnalysis=FrequencyAnalysis,
                           create_calculator=create_calculator)


def molecule(smiles, mapping):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    if mapping != "none":
        for index, atom in enumerate(mol.GetAtoms()):
            atom.SetAtomMapNum(7 + 12 * index)
    if mapping == "reordered":
        mol = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    mol.SetProp("source_marker", "unchanged")
    return mol


def runner(options):
    obj = cmin.__new__(cmin)
    obj.args = set_options({"program": "tblite", **options})
    obj.args.log = SimpleNamespace(write=lambda message: None)
    return obj


def compare(reference, mol, charge, mult, specs, target="minima", fmax=0.05, steps=1000):
    # This is the exact Explorer invocation used by CMIN before the migration.
    constraints = coupled_famex_constraints(specs) if specs and 'fixinternals_' in specs else specs
    original = _build_ase_atoms(mol, charge, mult)
    result = reference.Explorer(
        atoms=original, backend="tblite", target=target, strategy="local",
        default_charge=charge, default_spin=mult, constraints=constraints, verbose=0,
    ).run(fmax=fmax, steps=steps)
    assert result["converged"], "The pre-migration reference must itself converge"
    expected = result["optimized_atoms"]
    actual, energy, success, message = _run_famex_worker(
        Chem.Mol(mol), "parity", charge, mult, specs, "tblite", target, fmax, steps,
    )
    assert success, message
    # Compare corresponding atoms directly, without alignment or permutations:
    # either operation could conceal atom-identity or frozen-position defects.
    np.testing.assert_allclose(actual.GetConformer().GetPositions(), expected.positions, rtol=0, atol=5e-4)
    assert energy / EV_TO_KCAL == pytest.approx(expected.get_potential_energy(), abs=2e-5)
    assert atom_map_to_index(actual) == atom_map_to_index(mol)
    assert [a.GetSymbol() for a in actual.GetAtoms()] == original.get_chemical_symbols()
    assert actual.GetProp("source_marker") == "unchanged"
    return actual, expected


STATES = [
    pytest.param("CCO", None, {}, (0, 1), id="neutral-inferred"),
    pytest.param("C[NH3+]", None, {}, (1, 1), id="cation-inferred"),
    pytest.param("C[O-]", None, {}, (-1, 1), id="anion-inferred"),
    pytest.param("C[CH2]", None, {}, (0, 2), id="radical-inferred"),
    pytest.param("CO", (1, 2), {}, (1, 2), id="stored-charge-doublet"),
    pytest.param("CO", (1, 2), {"charge": 0, "mult": 1}, (0, 1), id="zero-singlet-override"),
    pytest.param("CO", (0, 1), {"charge": 1, "mult": 2}, (1, 2), id="cation-doublet-override"),
]


@pytest.mark.parametrize("smiles, stored, overrides, expected_state", STATES)
@pytest.mark.parametrize("mapping", ["none", "mapped", "reordered"])
@pytest.mark.parametrize("frozen", [False, True])
def test_native_geometry_and_energy_parity_for_electronic_states(
    reference, smiles, stored, overrides, expected_state, mapping, frozen,
):
    mol = molecule(smiles, mapping)
    if stored is not None:
        store_charge_mult(mol, *stored)
    obj = runner(overrides)
    charge, mult = resolve_charge_mult(obj.args.charge, obj.args.mult, mol=mol)
    assert (charge, mult) == expected_state
    if frozen:
        obj.args.constraints_atoms = [mol.GetAtomWithIdx(0).GetAtomMapNum() if mapping != "none" else 0]
    specs = obj._build_famex_constraints(mol)
    actual, _ = compare(reference, mol, charge, mult, specs)
    if frozen:
        np.testing.assert_array_equal(actual.GetConformer().GetPositions()[0], mol.GetConformer().GetPositions()[0])


@pytest.mark.parametrize("mapping", ["none", "mapped", "reordered"])
@pytest.mark.parametrize("kind", ["distance", "angle", "dihedral", "combined", "frozen-combined"])
def test_native_internal_constraint_geometry_parity(reference, mapping, kind):
    mol = molecule("CCCO", mapping)
    obj = runner({})
    indices = [atom_map_to_index(mol)[7 + 12 * i] for i in range(4)] if mapping != "none" else list(range(4))
    labels = [7 + 12 * i for i in range(4)] if mapping != "none" else indices
    conf = mol.GetConformer()
    bond = rdMolTransforms.GetBondLength(conf, *indices[:2]) + 0.03
    angle = rdMolTransforms.GetAngleDeg(conf, *indices[:3]) + 2
    dihedral = rdMolTransforms.GetDihedralDeg(conf, *indices) + 3
    if kind in ("distance", "combined", "frozen-combined"):
        obj.args.constraints_dist = [[*labels[:2], bond]]
    if kind in ("angle", "combined", "frozen-combined"):
        obj.args.constraints_angle = [[*labels[:3], angle]]
    if kind in ("dihedral", "combined", "frozen-combined"):
        obj.args.constraints_dihedral = [[*labels, dihedral]]
    if kind == "frozen-combined":
        obj.args.constraints_atoms = [labels[0]]
    specs = obj._build_famex_constraints(mol)
    actual, _ = compare(reference, mol, 0, 1, specs)
    conf = actual.GetConformer()
    if obj.args.constraints_dist:
        assert rdMolTransforms.GetBondLength(conf, *indices[:2]) == pytest.approx(bond, abs=1e-7)
    if obj.args.constraints_angle:
        assert rdMolTransforms.GetAngleDeg(conf, *indices[:3]) == pytest.approx(angle, abs=1e-6)
    if obj.args.constraints_dihedral:
        difference = (rdMolTransforms.GetDihedralDeg(conf, *indices) - dihedral + 180) % 360 - 180
        assert abs(difference) < 1e-6
    if kind == "frozen-combined":
        np.testing.assert_array_equal(conf.GetPositions()[indices[0]], mol.GetConformer().GetPositions()[indices[0]])


@pytest.mark.parametrize("smiles", ["O", "C", "C=O", "N#N"])
def test_native_symmetric_and_linear_geometry_parity(reference, smiles):
    mol = molecule(smiles, "mapped")
    compare(reference, mol, 0, 1, None)


@pytest.mark.parametrize("mapping", ["none", "mapped", "reordered"])
@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("smiles, charge, mult", [("CO", 0, 3), ("CCO", 2, 3), ("O=O", 0, 3)])
def test_requested_high_spin_matches_explicit_tblite_not_legacy_spin_bug(
    reference, mapping, frozen, smiles, charge, mult,
):
    from ase.optimize import LBFGS
    from tblite.ase import TBLite
    from aqme.ase_constraints import constraints_from_specs

    mol = molecule(smiles, mapping)
    obj = runner({"charge": charge, "mult": mult})
    if frozen:
        obj.args.constraints_atoms = [mol.GetAtomWithIdx(0).GetAtomMapNum() if mapping != "none" else 0]
    specs = obj._build_famex_constraints(mol)
    # FAMEX 0.5.0 drops `mult` instead of translating it to `multiplicity`.
    # Use the independent, public ASE/TBLITE interfaces as the spin-aware oracle.
    expected = _build_ase_atoms(mol, charge, mult)
    expected.calc = TBLite(method="GFN2-xTB", charge=charge, multiplicity=mult, verbosity=0)
    expected.set_constraint(constraints_from_specs(specs))
    with LBFGS(expected, logfile=None) as optimizer:
        assert optimizer.run(fmax=0.05, steps=1000)
    actual, energy, success, message = _run_famex_worker(
        Chem.Mol(mol), "high-spin", charge, mult, specs, "tblite", "minima", 0.05, 1000,
    )
    assert success, message
    np.testing.assert_allclose(actual.GetConformer().GetPositions(), expected.positions, rtol=0, atol=1e-7)
    assert energy / EV_TO_KCAL == pytest.approx(expected.get_potential_energy(), abs=1e-7)
    assert atom_map_to_index(actual) == atom_map_to_index(mol)
    if frozen:
        np.testing.assert_array_equal(actual.GetConformer().GetPositions()[0], mol.GetConformer().GetPositions()[0])
    # At the same geometry the old wrapper uses a different electronic state.
    # This proves the correction affects the native energy, not just metadata.
    legacy = reference.create_calculator(
        backend="tblite", model_name=None, model_path=None, device=None,
        default_charge=charge, default_spin=mult, charge=charge, mult=mult,
        needs_hessian=False, verbose=0,
    )
    expected.calc = legacy
    assert abs(expected.get_potential_energy() - energy / EV_TO_KCAL) > 1e-4


def test_native_transition_state_and_frequency_parity(reference):
    from aqme.tblite_backend import calculate_frequencies
    source = Path(__file__).parent / "cmin_TS/mol_1.sdf"
    mol = Chem.SDMolSupplier(str(source), removeHs=False)[0]
    mol.SetProp("source_marker", "unchanged")
    # Resolve the shallow TS modes more tightly than the default force cutoff
    # before comparing Cartesian coordinates at sub-milliangstrom precision.
    actual, expected = compare(reference, mol, -1, 1, None, target="ts", fmax=0.005)
    calc = reference.create_calculator(
        backend="tblite", model_name=None, model_path=None, device=None,
        default_charge=-1, default_spin=1, charge=-1, mult=1, needs_hessian=True, verbose=0,
    )
    # Evaluate both Hessians at exactly the same geometry to isolate frequencies
    # from the optimization convergence threshold.
    atoms = _build_ase_atoms(actual, -1, 1)
    analysis = reference.FrequencyAnalysis(atoms, calc, verbose=0)
    old_frequencies = np.sort(analysis.get_frequencies())
    new_frequencies, modes = calculate_frequencies(_build_ase_atoms(actual, -1, 1), -1, 1)
    # FAMEX's adaptive Hessian first probes random tiny displacements. The
    # resulting SCC cache history gives sub-cm^-1 to ~1 cm^-1 variation in
    # high-frequency modes at its default electronic accuracy.
    np.testing.assert_allclose(np.sort(new_frequencies), old_frequencies, rtol=5e-4, atol=0.5)
    assert sum(new_frequencies < 0) == 1
    imaginary = modes[:, np.flatnonzero(new_frequencies < 0)[0]].reshape(-1, 3)
    assert actual.GetAtomWithIdx(int(np.argmax(np.linalg.norm(imaginary, axis=1)))).GetSymbol() == "C"
