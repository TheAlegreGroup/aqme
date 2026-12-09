"""Native CMIN/QDESCP must work when every FAMEX import is forbidden."""

import importlib.abc
import importlib
import os
from pathlib import Path
import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.atom_indices import atom_map_to_index, write_mapped_sdf
from aqme.charge import resolve_charge_mult, store_charge_mult
from aqme.cmin import cmin
from aqme.csearch import csearch
from aqme.qdescp import qdescp
from aqme.utils import load_sdf


@pytest.fixture(autouse=True)
def forbid_famex(monkeypatch):
    class NoFamex(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "famex" or fullname.startswith("famex."):
                raise AssertionError(f"TBLITE tried to import {fullname}")

    # Also prevent already imported modules from concealing a dependency.
    for name in list(sys.modules):
        if name == "famex" or name.startswith("famex."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [NoFamex(), *sys.meta_path])


def test_native_cli_aminoalcohols_csv_keeps_every_molecule_and_conformer(tmp_path):
    """Racemic and stereo-defined CSV entries must survive CSEARCH/CMIN/QDESCP."""
    if not all(shutil.which(executable) for executable in ("xtb", "obabel")):
        if os.environ.get("AQME_REQUIRE_TBLITE_PARITY") == "1":
            pytest.fail("CI must provide native xTB and Open Babel for QDESCP integration")
        pytest.skip("Native xTB and Open Babel required for descriptor integration")
    fixture = (Path(__file__).resolve().parents[1] /
               "Example_workflows/QDESCP_descriptor_gen/Organics_CSV_SMILES/CSV/aminoalcohols.csv")
    source = tmp_path / "aminoalcohols.csv"
    shutil.copyfile(fixture, source)
    original = source.read_bytes()
    process = subprocess.run(
        [sys.executable, "-m", "aqme", "--qdescp", "--input", "aminoalcohols.csv"],
        cwd=tmp_path, capture_output=True, text=True, timeout=240,
    )
    output = process.stdout + process.stderr
    assert process.returncode == 0, output
    assert "QDESCP raised an exception" not in output
    assert "Excluding rows without successful descriptor results" not in output
    assert "FAMEX" not in output
    assert source.read_bytes() == original
    expected = pd.read_csv(source)
    for level in ("denovo", "interpret", "full"):
        table = pd.read_csv(tmp_path / f"AQME-ROBERT_{level}_aminoalcohols.csv")
        assert table["code_name"].tolist() == expected["code_name"].tolist()
        assert table["SMILES"].tolist() == expected["SMILES"].tolist()
        assert np.isfinite(table["HOMO-LUMO gap"].to_numpy(dtype=float)).all()
        for symbol in ("O", "N"):
            assert np.isfinite(table[f"{symbol}_Partial charge"].to_numpy(dtype=float)).all()
    assert 'Pattern "O" validated' in output
    assert 'Pattern "N" validated' in output

    def check_geometry_stereo(mol, query, stage):
        # Reassign stereo from the actual coordinates: retained SDF tags alone
        # would not detect a stereocenter inverted by geometry optimization.
        geometry = Chem.Mol(mol)
        Chem.RemoveStereochemistry(geometry)
        Chem.AssignStereochemistryFrom3D(geometry, replaceExistingTags=True)
        Chem.AssignStereochemistry(geometry, cleanIt=True, force=True)
        assert geometry.GetNumAtoms() == query.GetNumAtoms(), stage
        assert geometry.HasSubstructMatch(query, useChirality=True), f"Changed input stereo in {stage}"
        return tuple(label for _, label in Chem.FindMolChiralCenters(geometry, includeUnassigned=False))

    racemic_realizations = {}
    defined_entries = []
    for row in expected.itertuples(index=False):
        code = row.code_name
        input_mol = Chem.MolFromSmiles(row.SMILES)
        centers = Chem.FindMolChiralCenters(input_mol, includeUnassigned=True)
        if any(label != "?" for _, label in centers):
            defined_entries.append(code)
        query = Chem.AddHs(input_mol)
        for stage, sdf in (
            ("CSEARCH", tmp_path / "CSEARCH" / f"{code}_rdkit.sdf"),
            ("CMIN all conformers", tmp_path / "CMIN/All_confs" / f"{code}_rdkit_xtb_all_confs.sdf"),
        ):
            records = load_sdf(sdf)
            assert records
            for record in records:
                check_geometry_stereo(record, query, f"{code}: {stage}")
        conformers = load_sdf(tmp_path / "CMIN" / f"{code}_rdkit_xtb.sdf")
        assert conformers
        realized = {check_geometry_stereo(record, query, f"{code}: CMIN filtered") for record in conformers}
        if any(label == "?" for _, label in centers):
            racemic_realizations[code] = realized
        results = sorted((tmp_path / "QDESCP").glob(f"{code}_rdkit_xtb_conf_*.json"))
        assert len(results) == len(conformers), f"Dropped a conformer of {code}"
        for result in results:
            data = json.loads(result.read_text())
            assert (data["charge"], data["mult"]) == (0, 1)
            assert np.isfinite(data["HOMO-LUMO gap"])
            for symbol in ("O", "N"):
                index = next(atom.GetIdx() for atom in conformers[0].GetAtoms() if atom.GetSymbol() == symbol)
                assert data[f"{symbol}_Partial charge"] == pytest.approx(data["Partial charge"][index])
            xyz = Chem.MolFromXYZBlock(result.with_suffix(".xyz").read_text())
            assert xyz is not None
            geometry = Chem.Mol(conformers[0])
            assert [atom.GetSymbol() for atom in xyz.GetAtoms()] == [atom.GetSymbol() for atom in geometry.GetAtoms()]
            geometry.RemoveAllConformers()
            geometry.AddConformer(Chem.Conformer(xyz.GetConformer()))
            check_geometry_stereo(geometry, query, f"{code}: QDESCP {result.stem}")
        assert (tmp_path / "QDESCP/boltz" / f"{code}_boltz.json").is_file()
    assert defined_entries, "The example must exercise an explicitly defined stereocenter"
    assert any(len(realized) > 1 for realized in racemic_realizations.values()), (
        "The example must exercise both realized enantiomers of an unspecified stereocenter"
    )


def input_molecule(tmp_path, mapped, state=(1, 2)):
    mol = Chem.AddHs(Chem.MolFromSmiles("CO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    if mapped:
        # Include explicitly mapped hydrogens and non-contiguous map numbers.
        for index, atom in enumerate(mol.GetAtoms()):
            atom.SetAtomMapNum(7 + 12 * index)
    store_charge_mult(mol, *state)
    mol.SetProp("source_marker", "preserve me")
    path = tmp_path / "molecule.sdf"
    with Chem.SDWriter(str(path)) as writer:
        write_mapped_sdf(writer, mol)
    return path, load_sdf(path)[0]


@pytest.mark.parametrize("program", ["xtb", "tblite"])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("override, expected", [
    ({}, (1, 2)),
    ({"charge": 0, "mult": 1}, (0, 1)),
    ({"charge": -1}, (-1, 2)),
])
def test_native_cmin_without_famex(tmp_path, monkeypatch, capsys, program, mapped, override, expected):
    monkeypatch.chdir(tmp_path)
    path, source = input_molecule(tmp_path, mapped)
    frozen = 7 if mapped else 0
    app = cmin(files=str(path), program=program, nprocs=1, auto_cluster=False,
               constraints_atoms=[frozen], **override)
    assert app.success
    for output in (tmp_path / f"CMIN/molecule_{program}.sdf", tmp_path / f"CMIN/All_confs/molecule_{program}_all_confs.sdf"):
        saved = load_sdf(output)
        assert len(saved) == 1
        mol = saved[0]
        assert resolve_charge_mult(mol=mol) == expected
        assert [a.GetSymbol() for a in mol.GetAtoms()] == [a.GetSymbol() for a in source.GetAtoms()]
        assert atom_map_to_index(mol) == atom_map_to_index(source)
        assert mol.GetProp("source_marker") == "preserve me"
        assert np.isfinite(float(mol.GetProp("Energy")))
        np.testing.assert_array_equal(mol.GetConformer().GetPositions()[0], source.GetConformer().GetPositions()[0])
        assert np.max(np.abs(mol.GetConformer().GetPositions() - source.GetConformer().GetPositions())) > 0.01
    assert "FAMEX" not in capsys.readouterr().out
    assert "FAMEX" not in (tmp_path / "CMIN_data.dat").read_text()


def test_native_cmin_frequencies_without_famex(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path, _ = input_molecule(tmp_path, mapped=True, state=(0, 1))
    app = cmin(files=str(path), program="tblite", nprocs=1, auto_cluster=False, freq=True)
    assert app.success
    report = (tmp_path / "CMIN/frecuencies.dat").read_text()
    assert "Negative frequencies: 0" in report
    assert "FAMEX" not in report + capsys.readouterr().out


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("state", [(0, 1), (1, 2), (-1, 2), (2, 3)])
def test_native_qdescp_optimizes_without_famex(tmp_path, monkeypatch, capsys, mapped, state):
    if not all(shutil.which(executable) for executable in ("xtb", "obabel")):
        if os.environ.get("AQME_REQUIRE_TBLITE_PARITY") == "1":
            pytest.fail("CI must provide native xTB and Open Babel for QDESCP integration")
        pytest.skip("Native xTB and Open Babel required for descriptor integration")
    monkeypatch.chdir(tmp_path)
    path, source = input_molecule(tmp_path, mapped)
    app = qdescp(files=str(path), nprocs=1, charge=state[0], mult=state[1], geom_opt=True,
                 auto_cluster=False, constraints_atoms=[7] if mapped else [])
    assert app.success
    optimized = load_sdf(tmp_path / "CMIN/molecule_xtb.sdf")[0]
    assert resolve_charge_mult(mol=optimized) == state
    assert atom_map_to_index(optimized) == atom_map_to_index(source)
    if mapped:
        np.testing.assert_array_equal(optimized.GetConformer().GetPositions()[0], source.GetConformer().GetPositions()[0])
    assert np.max(np.abs(optimized.GetConformer().GetPositions() - source.GetConformer().GetPositions())) > 0.01
    data = json.loads((tmp_path / "QDESCP/molecule_xtb_conf_1.json").read_text())
    assert (data["charge"], data["mult"]) == state
    assert sum(data["Partial charge"]) == pytest.approx(state[0], abs=1e-4)
    assert "FAMEX" not in capsys.readouterr().out
    assert "FAMEX" not in (tmp_path / "QDESCP_data.dat").read_text()


def test_native_cmin_ts_without_famex(tmp_path, monkeypatch, capsys):
    source = Path(__file__).parent / "cmin_TS/mol_1.sdf"
    monkeypatch.chdir(tmp_path)
    app = cmin(files=str(source), program="tblite", nprocs=1, auto_cluster=False,
               charge=-1, target="ts", freq=True)
    assert app.success
    report = (tmp_path / "CMIN/frecuencies.dat").read_text()
    assert "Negative frequencies: 1" in report
    assert "(C)" in report.split("Top moving atoms:")[1].splitlines()[1]
    assert "FAMEX" not in capsys.readouterr().out


def test_native_process_workers_match_serial_geometries(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path, source = input_molecule(tmp_path, mapped=True, state=(0, 1))
    with Chem.SDWriter(str(path)) as writer:
        for index in range(3):
            mol = Chem.Mol(source)
            mol.SetIntProp("record", index)
            position = mol.GetConformer().GetAtomPosition(2)
            position.x += 0.02 * index
            mol.GetConformer().SetAtomPosition(2, position)
            write_mapped_sdf(writer, mol)
    module = importlib.import_module("aqme.cmin")
    executor = module.concurrent.futures.ProcessPoolExecutor
    pools = []

    def real_pool(**kwargs):
        pools.append(kwargs)
        return executor(**kwargs)

    monkeypatch.setattr(module, "_spawn_is_safe", lambda: True)
    monkeypatch.setattr(module.concurrent.futures, "ProcessPoolExecutor", real_pool)
    for workers, destination in ((1, "serial"), (3, "parallel")):
        app = cmin(files=str(path), program="tblite", nprocs=workers,
                   auto_cluster=False, destination=destination, constraints_atoms=[7])
        assert app.success
    assert len(pools) == 1, "The native process path must actually execute"
    assert "FAMEX" not in capsys.readouterr().out
    serial = load_sdf(tmp_path / "serial/All_confs/molecule_tblite_all_confs.sdf")
    parallel = load_sdf(tmp_path / "parallel/All_confs/molecule_tblite_all_confs.sdf")
    assert len(serial) == len(parallel) == 3
    for expected, actual in zip(serial, parallel):
        assert actual.GetProp("record") == expected.GetProp("record")
        assert atom_map_to_index(actual) == atom_map_to_index(expected)
        np.testing.assert_array_equal(actual.GetConformer().GetPositions(), expected.GetConformer().GetPositions())
        assert float(actual.GetProp("Energy")) == pytest.approx(float(expected.GetProp("Energy")), abs=1e-7)


def test_native_cli_cmin_uses_direct_tblite(tmp_path):
    path, _ = input_molecule(tmp_path, mapped=True, state=(0, 1))
    # A separate interpreter checks the real command-line entry point as well.
    blocker = tmp_path / "sitecustomize.py"
    blocker.write_text(
        "import sys\nimport importlib.abc\n"
        "class BlockFamex(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'famex' or fullname.startswith('famex.'):\n"
        "            raise AssertionError('FAMEX imported by CLI')\n"
        "sys.meta_path.insert(0, BlockFamex())\n"
    )
    env = dict(os.environ, PYTHONPATH=str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    process = subprocess.run(
        [sys.executable, "-m", "aqme", "--cmin", "--program", "tblite", "--files", str(path),
         "--nprocs", "1", "--constraints_atoms", "[7]"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert "FAMEX" not in process.stdout + process.stderr
    assert load_sdf(tmp_path / "CMIN/molecule_tblite.sdf")


@pytest.mark.parametrize("workflow", ["cmin", "qdescp"])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("origin", ["csearch_sdf", "user_options", "charge_option", "mult_option"])
def test_native_methane_bond_lengths_follow_charge_and_spin(
    tmp_path, monkeypatch, capsys, workflow, mapped, origin,
):
    """The real CSEARCH -> CMIN/QDESCP handoff must change the geometry.

    Start all three states from identical coordinates and compare C-H bond
    lengths, so a metadata-only fix or rigid translation cannot pass. An
    independent ASE/TBLITE optimization verifies which electronic state was
    actually used, including explicit zero/singlet overrides of SDF metadata.
    """
    from ase import Atoms
    from ase.optimize import LBFGS
    from tblite.ase import TBLite
    from aqme.cmin import EV_TO_KCAL

    if workflow == "qdescp" and not all(shutil.which(executable) for executable in ("xtb", "obabel")):
        if os.environ.get("AQME_REQUIRE_TBLITE_PARITY") == "1":
            pytest.fail("CI must provide native xTB and Open Babel for QDESCP integration")
        pytest.skip("Native xTB and Open Babel required for descriptor integration")

    states = [(0, 1), (2, 1), (0, 3)]
    bond_lengths = {}
    initial_geometry = None
    for charge, mult in states:
        directory = tmp_path / f"charge_{charge}_mult_{mult}"
        directory.mkdir()
        monkeypatch.chdir(directory)
        if origin == "csearch_sdf":
            file_state, options = (charge, mult), {}
        elif origin == "user_options":
            file_state, options = (2, 3), {"charge": charge, "mult": mult}
        elif origin == "charge_option":
            file_state, options = (2 if charge == 0 else 0, mult), {"charge": charge}
        else:
            file_state, options = (charge, 3 if mult == 1 else 1), {"mult": mult}

        search = csearch(
            smi="[CH4:7]" if mapped else "C", name="methane", program="rdkit",
            charge=file_state[0], mult=file_state[1], sample=1, auto_sample=False,
            auto_cluster=False, nprocs=1,
        )
        assert search.success
        source = directory / "CSEARCH/methane_rdkit.sdf"
        inputs = load_sdf(source)
        assert len(inputs) == 1
        mol = inputs[0]
        assert resolve_charge_mult(mol=mol) == file_state
        assert mol.GetNumAtoms() == 5
        positions = mol.GetConformer().GetPositions()
        if initial_geometry is None:
            initial_geometry = positions.copy()
        np.testing.assert_array_equal(positions, initial_geometry)

        expected = Atoms([atom.GetSymbol() for atom in mol.GetAtoms()], positions=positions)
        expected.calc = TBLite(method="GFN2-xTB", charge=charge, multiplicity=mult, verbosity=0)
        with LBFGS(expected, logfile=None) as optimizer:
            assert optimizer.run(fmax=0.01, steps=1000)

        if workflow == "cmin":
            result = cmin(files=str(source), program="tblite", nprocs=1,
                          auto_cluster=False, opt_fmax=0.01, **options)
        else:
            result = qdescp(files=str(source), nprocs=1, geom_opt=True,
                            auto_cluster=False, opt_fmax=0.01, **options)
        assert result.success
        method = "tblite" if workflow == "cmin" else "xtb"
        for output in (directory / f"CMIN/methane_rdkit_{method}.sdf",
                       directory / f"CMIN/All_confs/methane_rdkit_{method}_all_confs.sdf"):
            records = load_sdf(output)
            assert len(records) == 1
            optimized = records[0]
            assert resolve_charge_mult(mol=optimized) == (charge, mult)
            assert atom_map_to_index(optimized) == atom_map_to_index(mol)
            # SDF rounds Cartesian coordinates to four decimal places.
            np.testing.assert_allclose(optimized.GetConformer().GetPositions(),
                                       expected.positions, rtol=0, atol=6e-5)
            assert float(optimized.GetProp("Energy")) / EV_TO_KCAL == pytest.approx(
                expected.get_potential_energy(), abs=1e-7,
            )

        carbon = next(atom.GetIdx() for atom in optimized.GetAtoms() if atom.GetSymbol() == "C")
        hydrogen = [atom.GetIdx() for atom in optimized.GetAtoms() if atom.GetSymbol() == "H"]
        coordinates = optimized.GetConformer().GetPositions()
        bond_lengths[(charge, mult)] = np.sort(np.linalg.norm(coordinates[hydrogen] - coordinates[carbon], axis=1))
        if workflow == "qdescp":
            data = json.loads((directory / "QDESCP/methane_rdkit_xtb_conf_1.json").read_text())
            assert (data["charge"], data["mult"]) == (charge, mult)
            assert sum(data["Partial charge"]) == pytest.approx(charge, abs=1e-4)

    for index, first in enumerate(states):
        for second in states[index + 1:]:
            difference = np.max(np.abs(bond_lengths[first] - bond_lengths[second]))
            assert difference > 0.01, f"CH4 states {first} and {second} have indistinguishable C-H lengths: {bond_lengths}"
    assert "FAMEX" not in capsys.readouterr().out


def test_native_linear_frequencies_are_rotation_invariant(tmp_path):
    """Use ASE's independent finite differences, not FAMEX's projector."""
    from ase import Atoms
    from ase.vibrations import Vibrations
    from tblite.ase import TBLite
    from aqme.tblite_backend import calculate_frequencies

    atoms = Atoms("H2", positions=[[0, 0, -0.375], [0, 0, 0.375]])
    atoms.calc = TBLite(method="GFN2-xTB", charge=0, multiplicity=1, verbosity=0)
    vibrations = Vibrations(atoms, name=str(tmp_path / "h2-vibrations"), delta=0.005)
    vibrations.run()
    # H2 has one stretching mode. ASE does not use AQME's projection.
    expected = vibrations.get_frequencies().real.max()
    assert expected > 1000

    for direction in (np.array([0., 0., 1.]), np.array([1., 2., 3.]) / np.sqrt(14)):
        rotated = Atoms("H2", positions=[-0.375 * direction, 0.375 * direction])
        before = rotated.positions.copy()
        frequencies, modes = calculate_frequencies(rotated, 0, 1)
        assert frequencies.shape == (1,)
        assert modes.shape == (6, 1)
        assert frequencies[0] == pytest.approx(expected, rel=0.001, abs=1.0)
        np.testing.assert_array_equal(rotated.positions, before)
