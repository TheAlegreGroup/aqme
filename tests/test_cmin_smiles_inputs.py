"""SMILES/CSV generation must hand complete, named ensembles to CMIN."""

from concurrent.futures import Future
import importlib
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.cmin import cmin
from aqme.csearch import csearch
from aqme.csearch.utils import prepare_csv_files
from aqme.argument_parser import set_options
from aqme.utils import command_line_args, is_nested_call


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module("aqme.cmin")
    # RDKit SMILES generation does not invoke Open Babel. Keep real CSEARCH
    # generation/filtering and CMIN task scheduling; replace only calculators.
    monkeypatch.setattr("aqme.utils._check_openbabel", lambda self: None)
    monkeypatch.setattr(cmin, "_validate_backend_dependencies", lambda self: None)
    monkeypatch.setitem(sys.modules, "famex", SimpleNamespace())
    state = SimpleNamespace(done=False, calls=[], search_args=[], process_jobs=0)

    def search(**kwargs):
        assert is_nested_call()
        state.done = False
        state.search_args.append(kwargs)
        result = csearch(**kwargs)
        state.done = True
        return result

    def worker(mol, name, charge, mult, constraints, program, *args):
        assert state.done, "CSEARCH workers must finish before CMIN starts"
        assert not is_nested_call()
        state.calls.append((name, charge, mult, constraints, program, Chem.Mol(mol)))
        return mol, float(len(state.calls)), True, "optimized"

    class ProcessTransport:
        """Exercise both serialization hops without requiring native models."""
        def __init__(self, **kwargs):
            assert kwargs["max_workers"] == 3

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, *args):
            state.process_jobs += 1
            future = Future()
            future.set_result(pickle.loads(pickle.dumps(function(*pickle.loads(pickle.dumps(args))))))
            return future

    monkeypatch.setattr(module, "CSEARCH", search)
    monkeypatch.setattr(module, "_run_famex_worker", worker)
    monkeypatch.setattr(module, "_spawn_is_safe", lambda: True)
    monkeypatch.setattr(module.concurrent.futures, "ProcessPoolExecutor", ProcessTransport)
    return state


def all_confs(path):
    return list(Chem.SDMolSupplier(str(path), removeHs=False))


@pytest.mark.parametrize("nprocs", [1, 3])
@pytest.mark.parametrize("program", ["xtb", "mace"])
def test_smiles_full_default_sample_reaches_selected_backend(workflow, tmp_path, nprocs, program):
    result = cmin(
        smi="CCCCCCC", name="heptane.v2", program=program, nprocs=nprocs,
        auto_sample=False, auto_cluster=False, ewin_csearch=1000,
        initial_energy_threshold=0, energy_threshold=0,
        prefix="pre", suffix="post", destination="results/refined",
    )
    assert result.success
    assert Path.cwd() == tmp_path
    assert len(workflow.calls) == 25  # The QDESCP default of 5 must not apply.
    expected_backend = "tblite" if program == "xtb" else program
    assert {call[4] for call in workflow.calls} == {expected_backend}
    assert result.args.program == expected_backend
    assert workflow.search_args[0]["nprocs"] == nprocs
    assert (tmp_path / "results/CSEARCH/heptane.v2_rdkit.sdf").is_file()
    output = tmp_path / f"results/refined/All_confs/pre_heptane.v2_rdkit_{program}_post_all_confs.sdf"
    saved = all_confs(output)
    assert len(saved) == 25
    assert all(mol.GetProp("_Name").startswith(f"pre_heptane.v2_rdkit_{program}_post ") for mol in saved)
    assert all(mol.GetProp("SMILES_INPUT") == "CCCCCCC" for mol in saved)
    assert workflow.process_jobs == (24 if nprocs == 3 and program == "xtb" else 0)


@pytest.mark.parametrize("source_option", ["input", "files", "csv_name"])
def test_csv_names_row_settings_and_atom_maps_survive_both_stages(workflow, tmp_path, source_option):
    source_dir = tmp_path / "external inputs"
    source_dir.mkdir()
    csv = source_dir / "molecules.csv"
    pd.DataFrame([
        {"code_name": "mol", "SMILES": "[CH3:7][CH2:19][OH:31]", "sample": 8,
         "constraints_dist": "[[7,19,1.5]]", "charge": 0, "mult": 1},
        {"code_name": "mol_1", "SMILES": "[CH3:9][CH2:21][OH:33]", "sample": 12,
         "constraints_dist": "[[9,21,1.6]]", "charge": 0, "mult": 1},
        {"code_name": "charged", "SMILES": "C[NH3+]", "sample": 6,
         "constraints_dist": "[]", "charge": 1, "mult": 1},
        # Identical SMILES/settings under a second name must also be minimized.
        {"code_name": "charged_copy", "SMILES": "C[NH3+]", "sample": 6,
         "constraints_dist": "[]", "charge": 1, "mult": 1},
    ]).to_csv(csv, index=False)
    original = csv.read_bytes()
    result = cmin(
        **{source_option: str(csv)}, nprocs=3, auto_sample=False,
        auto_cluster=False, initial_energy_threshold=0, energy_threshold=0,
    )
    assert result.success
    assert csv.read_bytes() == original
    assert Path.cwd() == tmp_path
    expected = {"mol": 8, "mol_1": 12, "charged": 6, "charged_copy": 6}
    assert len(workflow.calls) == sum(expected.values())
    for name, count in expected.items():
        generated = all_confs(tmp_path / f"CSEARCH/{name}_rdkit.sdf")
        saved = all_confs(tmp_path / f"CMIN/All_confs/{name}_rdkit_xtb_all_confs.sdf")
        assert len(generated) == len(saved) == count
        assert all(mol.GetProp("_Name").startswith(f"{name}_rdkit_xtb ") for mol in saved)
        assert {mol.GetProp("SMILES_INPUT") for mol in saved} == {generated[0].GetProp("SMILES_INPUT")}
    mol_calls = [call for call in workflow.calls if call[0].startswith("mol_rdkit_")]
    other_calls = [call for call in workflow.calls if call[0].startswith("mol_1_rdkit_")]
    assert {call[3] for call in mol_calls} == {"fixinternals_bond 0,1 value=1.5"}
    assert {call[3] for call in other_calls} == {"fixinternals_bond 0,1 value=1.6"}
    assert [a.GetAtomMapNum() for a in mol_calls[0][5].GetAtoms()][:3] == [7, 19, 31]
    assert [a.GetAtomMapNum() for a in other_calls[0][5].GetAtoms()][:3] == [9, 21, 33]
    assert {(call[1], call[2], call[3]) for call in workflow.calls if call[0].startswith("charged")} == {(1, 1, None)}
    assert result.args.constraints_dist == []
    assert result.args.sample == 25


def test_csv_multi_smiles_global_state_overrides_and_row_clustering(workflow, tmp_path, monkeypatch):
    csv = tmp_path / "multi.csv"
    pd.DataFrame([{"code_name": "pair", "SMILES_left": "CCCCCCC", "SMILES_right": "CCCCCCO",
                   "sample": 9, "charge": 0, "mult": 1}]).to_csv(csv, index=False)
    clusters = []
    module = importlib.import_module("aqme.cmin")
    def cluster(self, mols, program, output, name, sample):
        clusters.append((name, sample))
        return mols[:sample]
    monkeypatch.setattr(module, "cluster_conformers", cluster)
    # Let CSEARCH generate more than the requested final sample, so CMIN must
    # retain the row's sample setting during its own final clustering.
    monkeypatch.setattr(csearch, "_cluster_if_needed", lambda self, path, name, sample: all_confs(path))
    result = cmin(input=str(csv), charge=1, mult=2, auto_sample="low",
                  initial_energy_threshold=0, energy_threshold=0, ewin_csearch=1000,
                  ewin_cmin=1000)
    assert result.success
    assert clusters == [("pair_left_rdkit_xtb", 9), ("pair_right_rdkit_xtb", 9)]
    assert {(call[1], call[2]) for call in workflow.calls} == {(1, 2)}
    assert len(all_confs(tmp_path / "CMIN/pair_left_rdkit_xtb.sdf")) == 9


def test_existing_search_outputs_are_excluded_and_failed_rows_reported(workflow, tmp_path):
    old = tmp_path / "CSEARCH"
    old.mkdir()
    stale = old / "bad_rdkit.sdf"
    stale.write_text("previous output")
    csv = tmp_path / "input.csv"
    pd.DataFrame([{"code_name": "good", "SMILES": "CCO"},
                  {"code_name": "bad", "SMILES": "invalid"}]).to_csv(csv, index=False)
    result = cmin(input=str(csv), sample=1, auto_sample=False)
    assert not result.success
    assert stale.read_text() == "previous output"
    assert not (tmp_path / "CMIN/bad_rdkit_xtb.sdf").exists()
    assert (tmp_path / "CSEARCH_1/good_rdkit.sdf").is_file()
    assert "CSEARCH produced no conformers for bad" in (tmp_path / "CMIN_data.dat").read_text()


@pytest.mark.parametrize("options, message", [
    ({"smi": "CCO"}, "Specify a name"),
    ({"smi": "CCO", "name": "x", "input": "x.csv"}, "one input source"),
    ({"input": "missing.csv"}, "existing CSV"),
    ({"input": "x.csv"}, "code_name"),
])
def test_invalid_smiles_inputs_stop_before_generation(workflow, tmp_path, options, message):
    (tmp_path / "x.csv").write_text("SMILES\nCCO\n")
    with pytest.raises(SystemExit):
        cmin(**options)
    assert workflow.calls == workflow.search_args == []
    assert message in (tmp_path / "CMIN_data.dat").read_text()


def test_cli_accepts_smiles_and_csearch_sampling_options(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["aqme", "--cmin", "--smi", "CCCC", "--name", "butane",
                                    "--program", "mace", "--sample", "30", "--nprocs", "3"])
    args = command_line_args()
    assert (args.cmin, args.smi, args.name, args.program, args.sample, args.nprocs) == (
        True, "CCCC", "butane", "mace", 30, 3,
    )


@pytest.mark.parametrize("origin", ["rdkit", "crest"])
@pytest.mark.parametrize("program", [None, "xtb", "tblite", "mace", "uma", "aimnet2", "orb", "so3lr", "MACE"])
def test_geometry_inputs_keep_method_history_in_filenames_and_records(workflow, tmp_path, origin, program):
    source = tmp_path / f"mol.v2_{origin}.sdf"
    mol = Chem.AddHs(Chem.MolFromSmiles("CO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    mol.SetProp("_Name", "mol.v2 1")
    with Chem.SDWriter(str(source)) as writer:
        writer.write(mol)
    original = source.read_bytes()
    workflow.done = True
    result = cmin(files=str(source), program=program, nprocs=1)
    assert result.success
    name = f"mol.v2_{origin}_{str(program or 'xtb').lower()}"
    for path in (tmp_path / "CMIN" / f"{name}.sdf",
                 tmp_path / "CMIN/All_confs" / f"{name}_all_confs.sdf"):
        saved = all_confs(path)
        assert [mol.GetProp("_Name") for mol in saved] == [f"{name} 1"]
    assert source.read_bytes() == original


def test_varfile_keeps_cmin_backend_and_explicit_sample(workflow, tmp_path):
    config = tmp_path / "settings.yaml"
    config.write_text(
        "program: mace\nsmi: CCCCCCC\nname: yaml_mol\nsample: 31\n"
        "auto_sample: false\nauto_cluster: false\ninitial_energy_threshold: 0\n"
        "energy_threshold: 0\newin_csearch: 1000\ndestination: refined\n"
    )
    result = cmin(varfile=str(config))
    assert result.success
    assert {call[4] for call in workflow.calls} == {"mace"}
    assert len(workflow.calls) == 31
    assert len(all_confs(tmp_path / "refined/All_confs/yaml_mol_rdkit_mace_all_confs.sdf")) == 31


def _echo_backend(mol, *args):
    """Model-free optimizer used to verify real process boundaries."""
    mol.SetIntProp("worker_pid", os.getpid())
    return mol, 0.0, True, "echo"


def _init_echo_backend():
    module = importlib.import_module("aqme.cmin")
    module._init_worker_env()
    module._run_famex_worker = _echo_backend


def test_real_spawn_pool_preserves_csearch_names_and_metadata(tmp_path, monkeypatch):
    module = importlib.import_module("aqme.cmin")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("aqme.utils._check_openbabel", lambda self: None)
    monkeypatch.setattr(cmin, "_validate_backend_dependencies", lambda self: None)
    monkeypatch.setattr(module, "_run_famex_worker", _echo_backend)
    monkeypatch.setattr(module, "_init_worker_env", _init_echo_backend)
    monkeypatch.setattr(module, "_spawn_is_safe", lambda: True)
    monkeypatch.setattr(module.multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    result = cmin(
        smi="CCCCCCC", name="spawn_mol", nprocs=2, sample=9,
        auto_sample=False, auto_cluster=False, initial_energy_threshold=0,
        energy_threshold=0, ewin_csearch=1000,
    )
    assert result.success
    generated = all_confs(tmp_path / "CSEARCH/spawn_mol_rdkit.sdf")
    saved = all_confs(tmp_path / "CMIN/All_confs/spawn_mol_rdkit_xtb_all_confs.sdf")
    assert len(generated) == len(saved) == 9
    assert saved[0].GetIntProp("worker_pid") == os.getpid()
    assert all(mol.GetIntProp("worker_pid") != os.getpid() for mol in saved[1:])
    assert [mol.GetProp("_Name") for mol in saved] == [f"spawn_mol_rdkit_xtb {i}" for i in range(1, 10)]
    assert all(mol.GetProp("SMILES_INPUT") == "CCCCCCC" for mol in saved)


def test_csearch_duplicate_policy_remains_optional(tmp_path):
    csv = tmp_path / "repeated.csv"
    pd.DataFrame([{"code_name": "a", "SMILES": "CCO"},
                  {"code_name": "b", "SMILES": "CCO"}]).to_csv(csv, index=False)
    args = set_options({"input": str(csv)})
    args.log = SimpleNamespace(write=lambda message: None)
    assert len(prepare_csv_files(args, str(csv))) == 1
    args.nodup_check = True
    assert [job[1] for job in prepare_csv_files(args, str(csv))] == ["a", "b"]
