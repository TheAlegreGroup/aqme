"""Check that short regressions detect representative faults in disposable code."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

from run_tests import stage_workspace

MUTATIONS = (
    ("shared_defaults", "aqme/argument_parser.py", "vars(options).update(deepcopy(var_dict))",
     "vars(options).update(var_dict)", "tests/test_option_isolation.py::test_default_lists_are_independent_across_calls"),
    ("unsorted_energy", "aqme/utils.py", "ranked = sorted(zip(energies, valid_mols), key=lambda item: item[0])",
     "ranked = list(zip(energies, valid_mols))", "tests/test_qprep_energy_selection.py::test_unsorted_records_are_selected_by_energy_with_stable_ties"),
    ("descriptor_atom_offset", "aqme/qdescp_utils.py", "idx_xtb = atom_idx", "idx_xtb = atom_idx + 1",
     "tests/test_atom_identity_boundaries.py::test_numbered_hydrogen_survives_smiles_and_descriptor_assignment"),
    ("racer_atom_offset", "aqme/csearch/utils.py", "reacting_atoms.append(atom_idx - 1)", "reacting_atoms.append(atom_idx)",
     "tests/test_atom_identity_boundaries.py::test_xyz_freeze_resolves_to_zero_based_atom_identity"),
    ("conformer_record_offset", "aqme/qdescp.py", "conf_idx = extract_conf_index(conf_name) - 1",
     "conf_idx = extract_conf_index(conf_name)",
     "tests/test_atom_identity_boundaries.py::test_qdescp_one_based_conformer_names_keep_bonds_maps_and_properties"),
    ("crest_atom_offset", "aqme/csearch/crest.py",
     'content += ",".join(str(int(val) + 1) for val in constraint[:n_indices])',
     'content += ",".join(str(int(val)) for val in constraint[:n_indices])',
     "tests/test_atom_identity_boundaries.py::test_crest_writer_converts_all_constraint_types_exactly_once"),
    ("sdf_map_truncation", "aqme/atom_indices.py", "writer.SetForceV3000(True)", "writer.SetForceV3000(False)",
     "tests/test_atom_identity_boundaries.py::test_sdf_serialization_does_not_truncate_large_user_labels"),
    ("backend_dictionary_order", "aqme/atom_indices.py", "return [values[index] for index in range(1, n_atoms + 1)]",
     "return list(values.values())",
     "tests/test_atom_identity_boundaries.py::test_morfeus_dictionary_order_cannot_shift_atomic_descriptors"),
    ("shared_conformer_constraints", "aqme/cmin.py",
     "task_constraints = [self._build_famex_constraints(task[0]) for task in tasks[1:]]",
     "task_constraints = [constraints for task in tasks[1:]]",
     "tests/test_atom_identity_boundaries.py::test_cmin_resolves_each_record_before_scheduling_workers"),
    ("mapped_hydrogen_removal", "aqme/csearch/crest.py",
     "params.removeHs = False\n    fragments = []", "params.removeHs = True\n    fragments = []",
     "tests/test_atom_identity_boundaries.py::test_crest_aggregate_keeps_h_labels_and_all_constraints"),
    ("renumber_loses_metadata", "aqme/atom_indices.py", "aligned.SetProp(name, mol.GetProp(name))", "pass",
     "tests/test_atom_identity_boundaries.py::test_conformer_alignment_preserves_charge_multiplicity_energy_and_name"),
    ("conformer_uses_inferred_instead_of_input_stereo", "aqme/atom_indices.py",
     "query = _conformer_alignment_query(reference)", "query = Chem.Mol(reference)",
     "tests/test_atom_identity_boundaries.py::test_unspecified_input_stereo_allows_both_realized_enantiomers"),
    ("conformer_ignores_declared_stereo", "aqme/atom_indices.py",
     "parameters.useChirality = True", "parameters.useChirality = False",
     "tests/test_atom_identity_boundaries.py::test_declared_sdf_stereo_and_unrelated_metadata_stay_strict"),
    ("csv_ignores_charge_override", "aqme/csearch/utils.py",
     'charge = args.charge if args.charge is not None else get_csv_value("charge", None)',
     'charge = get_csv_value("charge", args.charge)',
     "tests/test_charge_mult_handoffs.py::test_real_csearch_keeps_record_state_and_honors_each_override"),
    ("sdf_ignores_state_override", "aqme/utils.py",
     'states = [resolve_charge_mult(args.charge, args.mult, mol) for mol in mols]',
     'states = [resolve_charge_mult(mol=mol) for mol in mols]',
     "tests/test_charge_mult_handoffs.py::test_real_csearch_keeps_record_state_and_honors_each_override"),
    ("famex_uses_unpaired_instead_of_multiplicity", "aqme/cmin.py",
     '                default_charge=charge,\n                default_spin=mult,',
     '                default_charge=charge,\n                default_spin=mult - 1,',
     "tests/test_charge_mult_handoffs.py::test_cmin_keeps_each_records_state_through_backend_filters_and_frequency"),
    ("tblite_ignores_multiplicity", "aqme/tblite_backend.py",
     'charge=int(charge), multiplicity=int(mult),',
     'charge=int(charge), multiplicity=None,',
     "tests/test_tblite_backend.py::test_calculator_receives_explicit_charge_and_multiplicity"),
    ("xyz_loses_multiplicity", "aqme/charge.py", "file_mult=values.get('mult')", "file_mult=None",
     "tests/test_charge_mult_handoffs.py::test_xyz_state_is_read_from_its_own_frame"),
    ("xyz_reuses_first_frame_state", "aqme/cmin.py", "zip(mols, states)", "zip(mols, [states[0]] * len(mols))",
     "tests/test_charge_mult_frame_alignment.py::test_xyz_frame_states_stay_paired_after_real_conversion"),
    ("xyz_drops_nonstandard_valence", "aqme/qprep.py",
     'Chem.SDMolSupplier(sdf_path, removeHs=False, sanitize=False)',
     'Chem.SDMolSupplier(sdf_path, removeHs=False, sanitize=True)',
     "tests/test_charge_mult_transition_geometries.py::test_nonstandard_xyz_valence_keeps_geometry_and_each_frames_state"),
)


def run(artifacts):
    started = time.perf_counter()
    project = Path(__file__).resolve().parents[1]
    artifacts = Path(artifacts).resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(prefix="aqme-mutations-") as temporary:
        workspace = Path(temporary)
        stage_workspace(project, workspace)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env["PYTHONPATH"] = str(workspace) + os.pathsep + env.get("PYTHONPATH", "")

        def check(name, targets):
            xml = artifacts / f"{name}.xml"
            command = [sys.executable, "-m", "pytest", "-q", "-o", f"cache_dir={workspace / 'cache'}",
                       "--basetemp", str(workspace / f"tmp-{name}"), f"--junitxml={xml}", *targets]
            with (artifacts / f"{name}.log").open("w", encoding="utf-8") as output:
                code = subprocess.run(command, cwd=workspace, env=env, stdout=output, stderr=subprocess.STDOUT).returncode
            data = ET.parse(xml).getroot() if xml.exists() else None
            failures = len(data.findall(".//failure")) if data is not None else 0
            errors = len(data.findall(".//error")) if data is not None else 1
            return code, failures, errors

        baseline = check("baseline", [mutation[-1] for mutation in MUTATIONS])
        if baseline != (0, 0, 0):
            print(f"Mutation baseline did not pass; inspect {artifacts / 'baseline.log'}")
            return 1
        for name, relative, before, after, target in MUTATIONS:
            source = workspace / relative
            original = source.read_bytes()
            text = source.read_text(encoding="utf-8")
            if text.count(before) != 1:
                raise ValueError(f"Mutation {name} no longer matches exactly one source location")
            try:
                source.write_text(text.replace(before, after), encoding="utf-8", newline="\n")
                code, failures, errors = check(name, [target])
                killed = code == 1 and failures > 0 and errors == 0
                results.append({"mutation": name, "detected": killed})
                print(f"{name}: {'detected' if killed else 'NOT detected'}")
            finally:
                source.write_bytes(original)
    (artifacts / "mutation-results.json").write_text(json.dumps({"elapsed_seconds": time.perf_counter() - started, "results": results}, indent=2), encoding="utf-8")
    return 0 if all(item["detected"] for item in results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    raise SystemExit(run(parser.parse_args().artifacts))
