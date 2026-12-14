"""Classify quick regressions without changing existing test functions."""

from pathlib import Path

FAST_FILES = {
    "test_absolute_paths.py", "test_boltzmann_validation.py", "test_cluster_termination.py",
    "test_cmin_convergence.py", "test_cmin_frequency_geometry.py", "test_cmin_process_properties.py",
    "test_cmin_smiles_inputs.py",
    "test_conformer_energy_windows.py", "test_csearch_torsion_limit.py", "test_dependency_guidance.py",
    "test_descriptor_failures.py", "test_descriptor_io_cache.py", "test_frozen_atom_constraints.py",
    "test_input_preservation.py", "test_nmr_json_compatibility.py", "test_option_isolation.py",
    "test_orca_parallel_directives.py", "test_output_names.py", "test_qcorr_accepted_duplicates.py",
    "test_qcorr_frequency_cutoff.py", "test_qcorr_timing_json.py", "test_qcorr_transition_state.py",
    "test_qdescp_identifiers.py", "test_qdescp_pdb.py", "test_qdescp_result_ownership.py",
    "test_qprep_energy_selection.py", "test_qprep_orca_output.py", "test_rms_preparation.py",
    "test_truncated_qm_outputs.py",
    "test_reproducibility.py",
    "test_parallel_work_and_logs.py",
    "test_qdescp_conformer_parallelism.py",
    "test_version_source.py",
    "test_qdescp_empty_conformers.py",
    "test_tblite_backend.py",
}


def pytest_configure(config):
    config.addinivalue_line("markers", "fast: short regressions without native model optimization or downloads")


def pytest_collection_modifyitems(items):
    import pytest
    for item in items:
        if Path(str(item.path)).name in FAST_FILES:
            item.add_marker(pytest.mark.fast)
