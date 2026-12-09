"""Native single points must consume the authoritative geometry and atom order."""

from collections import defaultdict
from contextvars import ContextVar
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from aqme.atom_indices import atom_map_to_index, write_mapped_sdf
from aqme.cmin import cmin
from aqme.csearch import csearch
from aqme.qdescp import qdescp
from aqme.utils import load_sdf


MAPPED_PROPANOL = (
    "[C:7]([H:71])([H:72])([H:73])"
    "[C:19]([H:74])([H:75])[C:31]([H:76])([H:77])[O:43][H:59]"
)
SCENARIOS = [
    ("unmapped", "none"), ("mapped", "none"), ("reordered", "none"),
    ("mapped", "frozen"), ("mapped", "distance"), ("mapped", "angle"),
    ("mapped", "dihedral"), ("reordered", "combined"),
]


def constraint_options(kind):
    options = {}
    if kind == "frozen":
        options["constraints_atoms"] = [71]  # An explicitly mapped methyl H.
    if kind == "combined":
        options["constraints_atoms"] = [7]
    if kind in ("distance", "combined"):
        options["constraints_dist"] = [[7, 19, 1.55]]
    if kind in ("angle", "combined"):
        options["constraints_angle"] = [[7, 19, 31, 112.0]]
    if kind in ("dihedral", "combined"):
        options["constraints_dihedral"] = [[7, 19, 31, 43, 75.0]]
    return options


def constraint_values(mol, options):
    """Measure by map label, independently of AQME's index translation."""
    mapping = atom_map_to_index(mol)
    conf = mol.GetConformer()
    values = {}
    for label in options.get("constraints_atoms", []):
        values[("frozen", label)] = np.array(conf.GetAtomPosition(mapping[label]))
    for labels, function, key in (
        (options.get("constraints_dist", []), rdMolTransforms.GetBondLength, "distance"),
        (options.get("constraints_angle", []), rdMolTransforms.GetAngleDeg, "angle"),
        (options.get("constraints_dihedral", []), rdMolTransforms.GetDihedralDeg, "dihedral"),
    ):
        for constraint in labels:
            values[(key, *constraint[:-1])] = function(conf, *(mapping[label] for label in constraint[:-1]))
    return values


def assert_constraints_preserved(actual, source, options, geom_opt):
    actual_values = constraint_values(actual, options)
    source_values = constraint_values(source, options)
    for key, value in actual_values.items():
        if key[0] == "frozen":
            np.testing.assert_array_equal(value, source_values[key])
        elif not geom_opt:
            assert value == pytest.approx(source_values[key], abs=1e-8)
    # CSEARCH uses force-field restraints; direct TBLITE uses hard constraints.
    # Allow for their respective tolerances and SDF's four-decimal coordinates.
    distance_tolerance = 2e-4 if geom_opt else 0.005
    angular_tolerance = 0.02 if geom_opt else 0.25
    for key, constraints, tolerance in (
        ("distance", options.get("constraints_dist", []), distance_tolerance),
        ("angle", options.get("constraints_angle", []), angular_tolerance),
        ("dihedral", options.get("constraints_dihedral", []), angular_tolerance),
    ):
        for constraint in constraints:
            difference = actual_values[(key, *constraint[:-1])] - constraint[-1]
            if key == "dihedral":
                difference = (difference + 180) % 360 - 180
            assert abs(difference) < tolerance, (key, difference)


@pytest.mark.parametrize("geom_opt", [True, False], ids=["cmin-geometry", "csearch-geometry"])
@pytest.mark.parametrize("mapping, kind", SCENARIOS, ids=[f"{m}-{k}" for m, k in SCENARIOS])
def test_native_morfeus_single_points_receive_expected_geometry_and_atom_identity(
    tmp_path, monkeypatch, geom_opt, mapping, kind,
):
    if not all(shutil.which(executable) for executable in ("xtb", "obabel")):
        if os.environ.get("AQME_REQUIRE_TBLITE_PARITY") == "1":
            pytest.fail("CI must provide native xTB and Open Babel for geometry handoff tests")
        pytest.skip("Native xTB and Open Babel required")
    monkeypatch.chdir(tmp_path)
    options = constraint_options(kind)
    filtering = dict(auto_cluster=False, initial_energy_threshold=0.0, energy_threshold=0.0, rms_threshold=0.0)
    search = csearch(
        smi="CCCO" if mapping == "unmapped" else MAPPED_PROPANOL,
        name="handoff", program="rdkit", sample=3, auto_sample=False, nprocs=1,
        **filtering, **deepcopy(options),
    )
    assert search.success
    source = tmp_path / "CSEARCH/handoff_rdkit.sdf"
    generated = load_sdf(source)
    assert len(generated) >= 2, "Exercise multiple independently identified conformers"
    selected = []
    for index, mol in enumerate(generated[:2]):
        if mapping == "reordered" and index == 1:
            original = mol
            mol = Chem.RenumberAtoms(original, list(reversed(range(original.GetNumAtoms()))))
            for key in original.GetPropNames(includePrivate=True):
                mol.SetProp(key, original.GetProp(key))
        mol.SetProp("handoff_record", str(index))
        selected.append(mol)
    with Chem.SDWriter(str(source)) as writer:
        for mol in selected:
            write_mapped_sdf(writer, mol)
    original_bytes = source.read_bytes()
    inputs = {mol.GetProp("handoff_record"): mol for mol in load_sdf(source)}
    first, second = inputs["0"], inputs["1"]
    second_order = list(range(second.GetNumAtoms()))
    if mapping != "unmapped":
        second_indices = atom_map_to_index(second)
        second_order = [second_indices[atom.GetAtomMapNum()] for atom in first.GetAtoms()]
    assert np.max(np.abs(first.GetConformer().GetPositions() -
                         second.GetConformer().GetPositions()[second_order])) > 0.01, (
        "Distinct source geometries are required to detect reuse of the first conformer"
    )

    module = importlib.import_module("aqme.qdescp")
    utils = importlib.import_module("aqme.qdescp_utils")
    # Context follows each conformer's real descriptor job through the shared
    # worker pool. No numerical backend or descriptor result is faked.
    current = ContextVar("handoff_conformer", default=None)
    templates, calls = {}, defaultdict(list)
    real_descriptors = module.calculate_morfeus_descriptors
    real_run_xtb = utils.XTB._run_xtb

    def observe_descriptors(xyz, owner, charge, mult, targets, name, structure_file=None):
        conformer = Path(xyz).stem
        templates[conformer] = Chem.Mol(load_sdf(structure_file)[0])
        token = current.set(conformer)
        try:
            return real_descriptors(xyz, owner, charge, mult, targets, name, structure_file=structure_file)
        finally:
            current.reset(token)

    def observe_single_point(calculator, mode, *args, **kwargs):
        name = current.get()
        assert name is not None, "Every native MORFEUS call must belong to a conformer"
        snapshot = {
            "elements": np.array(calculator._elements, copy=True),
            "coordinates": np.array(calculator._coordinates, copy=True),
            "method": calculator._method, "solvent": calculator._solvent,
            "charge": calculator._charge, "unpaired": calculator._n_unpaired,
            "mode": mode, "completed": False,
        }
        calls[name].append(snapshot)
        result = real_run_xtb(calculator, mode, *args, **kwargs)
        snapshot["completed"] = True
        return result

    monkeypatch.setattr(module, "calculate_morfeus_descriptors", observe_descriptors)
    monkeypatch.setattr(utils.XTB, "_run_xtb", observe_single_point)
    if not geom_opt:
        def unexpected_optimization(*args, **kwargs):
            pytest.fail("geom_opt=False must bypass CMIN optimization")
        monkeypatch.setattr(module, "CMIN", unexpected_optimization)
        monkeypatch.setattr(cmin, "_optimize_with_famex", unexpected_optimization)

    app = qdescp(
        files=str(source), geom_opt=geom_opt, nprocs=2,
        qdescp_atoms=[] if mapping == "unmapped" else [7, 59],
        **filtering, **deepcopy(options),
    )
    assert app.success
    assert source.read_bytes() == original_bytes
    saved = load_sdf(tmp_path / "CMIN" / ("handoff_rdkit_xtb.sdf" if geom_opt else "handoff_rdkit.sdf"))
    assert len(saved) == len(inputs) == len(templates) == len(calls) == 2
    authoritative = {mol.GetProp("handoff_record"): mol for mol in saved} if geom_opt else inputs
    reference = saved[0] if geom_opt else next(iter(inputs.values()))
    reference_labels = [atom.GetAtomMapNum() for atom in reference.GetAtoms()]
    seen_records = set()
    changed = False
    for name, template in templates.items():
        record = template.GetProp("handoff_record")
        seen_records.add(record)
        expected = authoritative[record]
        original = inputs[record]
        assert atom_map_to_index(expected) == atom_map_to_index(original)
        assert_constraints_preserved(template, original, options, geom_opt)
        if mapping == "unmapped":
            expected_indices = list(range(expected.GetNumAtoms()))
        else:
            assert [atom.GetAtomMapNum() for atom in template.GetAtoms()] == reference_labels
            indices = atom_map_to_index(expected)
            expected_indices = [indices[label] for label in reference_labels]
        expected_positions = expected.GetConformer().GetPositions()[expected_indices]
        expected_elements = [expected.GetAtomWithIdx(index).GetAtomicNum() for index in expected_indices]
        np.testing.assert_array_equal(template.GetConformer().GetPositions(), expected_positions)
        changed |= np.max(np.abs(expected.GetConformer().GetPositions() - original.GetConformer().GetPositions())) > 1e-3
        flavors = set()
        for snapshot in calls[name]:
            np.testing.assert_array_equal(snapshot["elements"], expected_elements)
            np.testing.assert_array_equal(snapshot["coordinates"], expected_positions)
            assert snapshot["charge"] == 0
            assert "opt" not in str(snapshot["mode"]).lower()
            if snapshot["completed"]:
                flavors.add((snapshot["method"], snapshot["solvent"], snapshot["unpaired"]))
        assert {("ptb", None, 0), ("2", None, 0), ("2", "h2o", 0), ("2", None, 2)} <= flavors
        result = json.loads((tmp_path / "QDESCP" / f"{name}.json").read_text())
        np.testing.assert_array_equal(np.asarray(result["coordinates"], dtype=float), expected_positions)
        assert np.isfinite(result["total energy"])
        if mapping != "unmapped":
            for label, symbol in ((7, "C"), (59, "H")):
                index = reference_labels.index(label)
                assert result[f"Atom_{label}_{symbol}_Partial charge"] == pytest.approx(result["Partial charge"][index])
    assert seen_records == set(inputs)
    if geom_opt:
        assert changed, "Use a preoptimized geometry that differs from the CSEARCH input"
