"""Real MACE-OMOL-0 geometries must reflect CMIN's electronic state."""

import os

import numpy as np
import pytest
from rdkit import Chem

from aqme.atom_indices import atom_map_to_index, write_mapped_sdf
from aqme.charge import resolve_charge_mult, store_charge_mult
from aqme.cmin import EV_TO_KCAL, cmin
from aqme.utils import load_sdf


STATES = [(0, 1), (2, 1), (0, 3)]
POSITIONS = np.array([
    [0, 0, 0], [.65, .65, .65], [-.65, -.65, .65],
    [-.65, .65, -.65], [.65, -.65, -.65],
])


@pytest.fixture(scope="module")
def mace_reference():
    """Bypass FAMEX and AQME when constructing the geometry oracle."""
    try:
        import famex  # noqa: F401
        from ase import Atoms
        from ase.optimize import LBFGS
        from mace.calculators import mace_omol
    except ImportError as exc:
        if os.environ.get("AQME_REQUIRE_MACE_STATE") == "1":
            pytest.fail(f"The mandatory MACE state reference could not load: {exc}")
        pytest.skip(f"Real MACE state reference unavailable: {exc}")

    calculator = mace_omol()
    references = {}
    for charge, mult in STATES:
        atoms = Atoms("CH4", positions=POSITIONS)
        # MACE consumes multiplicity directly through its public spin key.
        atoms.info.update(charge=charge, spin=mult)
        # ASE's cache does not include atoms.info in its state comparison.
        calculator.reset()
        atoms.calc = calculator
        with LBFGS(atoms, logfile=None) as optimizer:
            assert optimizer.run(fmax=0.0001, steps=300)
        references[(charge, mult)] = (
            atoms.positions.copy(), float(atoms.get_potential_energy()),
        )
    return references


@pytest.mark.parametrize("origin", ["sdf", "user_options", "charge_option", "mult_option"])
def test_real_cmin_mace_geometry_follows_charge_and_multiplicity(
    tmp_path, monkeypatch, mace_reference, origin,
):
    """Compare identical input coordinates with independently optimized states.

    Mapped hydrogens, zero charge and singlet overrides must survive the real
    SDF -> CMIN -> FAMEX -> MACE -> filtered/all-conformer SDF path.
    """
    bond_lengths = {}
    for charge, mult in STATES:
        directory = tmp_path / f"charge_{charge}_mult_{mult}"
        directory.mkdir()
        monkeypatch.chdir(directory)
        mol = Chem.AddHs(Chem.MolFromSmiles("C"))
        conformer = Chem.Conformer(mol.GetNumAtoms())
        for index, position in enumerate(POSITIONS):
            conformer.SetAtomPosition(index, position)
            mol.GetAtomWithIdx(index).SetAtomMapNum(7 + 12 * index)
        mol.AddConformer(conformer)
        mol.SetProp("source_marker", "preserve me")

        if origin == "sdf":
            stored, options = (charge, mult), {}
        elif origin == "user_options":
            stored, options = (2 if charge == 0 else 0, 3 if mult == 1 else 1), {
                "charge": charge, "mult": mult,
            }
        elif origin == "charge_option":
            stored, options = (2 if charge == 0 else 0, mult), {"charge": charge}
        else:
            stored, options = (charge, 3 if mult == 1 else 1), {"mult": mult}
        store_charge_mult(mol, *stored)
        source = directory / "methane.sdf"
        with Chem.SDWriter(str(source)) as writer:
            write_mapped_sdf(writer, mol)
        original = source.read_bytes()

        result = cmin(files=str(source), program="mace", nprocs=1,
                      auto_cluster=False, opt_fmax=0.0001, opt_steps=300, **options)
        assert result.success
        assert source.read_bytes() == original
        positions, energy = mace_reference[(charge, mult)]
        for output in (directory / "CMIN/methane_mace.sdf",
                       directory / "CMIN/All_confs/methane_mace_all_confs.sdf"):
            records = load_sdf(output)
            assert len(records) == 1
            optimized = records[0]
            assert resolve_charge_mult(mol=optimized) == (charge, mult)
            assert atom_map_to_index(optimized) == atom_map_to_index(mol)
            assert optimized.GetProp("source_marker") == "preserve me"
            # SDF rounds Cartesian coordinates to four decimal places.
            coordinates = optimized.GetConformer().GetPositions()
            np.testing.assert_allclose(coordinates, positions, rtol=0, atol=6e-5)
            assert float(optimized.GetProp("Energy")) / EV_TO_KCAL == pytest.approx(
                energy, abs=1e-6,
            )
        bond_lengths[(charge, mult)] = np.sort(
            np.linalg.norm(coordinates[1:] - coordinates[0], axis=1),
        )

    # Bond distances exclude rigid translation/rotation as an explanation.
    # Compare charge alone and multiplicity alone against the neutral singlet.
    for state in [(2, 1), (0, 3)]:
        assert np.max(np.abs(bond_lengths[state] - bond_lengths[(0, 1)])) > 5e-5
