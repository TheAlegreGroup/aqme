"""Recovery and nested searches must preserve inputs and earlier results."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.qdescp import qdescp
from aqme.utils import load_sdf


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("keep_xyz", [False, True])
def test_sdf_recovery_leaves_source_and_existing_xyz_untouched(
    tmp_path, monkeypatch, fallback, keep_xyz
):
    module = importlib.import_module("aqme.utils")
    source = tmp_path / "input.SDF"
    original = b"broken\n  AQME\n\nbad counts\n$$$$\n"
    source.write_bytes(original)
    sibling = source.with_suffix(".xyz")
    sibling.write_text("user geometry")
    outputs = []

    def convert(command, **kwargs):
        assert Path(command[2]) == source
        assert kwargs["check"] is True
        output = Path(command[-1][2:])
        assert output.parent != source.parent
        outputs.append(output)
        if command[3] == "-oxyz":
            output.write_text("2\nrecovered\nC 0 0 0\nO 1.4 0 0\n")
        elif fallback:
            output.write_bytes(original)
        else:
            with Chem.SDWriter(str(output)) as writer:
                writer.write(Chem.MolFromSmiles("CO"))

    monkeypatch.setattr(module.subprocess, "run", convert)
    mols = load_sdf(source, keep_xyz=keep_xyz)
    assert len(mols) == 1 and mols[0].GetNumAtoms() == 2
    assert source.read_bytes() == original
    assert sibling.read_text() == "user geometry"
    assert all(not output.exists() for output in outputs)
    kept = list(tmp_path.glob("input_recovered_*.xyz"))
    assert len(kept) == int(fallback and keep_xyz)


def test_failed_recovery_does_not_change_source(tmp_path, monkeypatch):
    module = importlib.import_module("aqme.utils")
    source = tmp_path / "broken.sdf"
    original = b"broken\n  AQME\n\nbad counts\n$$$$\n"
    source.write_bytes(original)

    def fail(*args, **kwargs):
        raise module.subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(module.subprocess, "run", fail)
    assert load_sdf(source) == [None]
    assert source.read_bytes() == original
    assert list(tmp_path.iterdir()) == [source]


def search_runner():
    obj = qdescp.__new__(qdescp)
    obj.args = set_options({})
    obj.args.log = SimpleNamespace(write=lambda message: None, finalize=lambda: None)
    return obj


def test_repeated_csearch_preserves_existing_directory_and_reads_only_new_files(tmp_path, monkeypatch):
    module = importlib.import_module("aqme.qdescp")
    obj = search_runner()
    old_dir = tmp_path / "CSEARCH"
    old_dir.mkdir()
    source = old_dir / "input.csv"
    pd.DataFrame({"code_name": ["mol"], "SMILES": ["CO"]}).to_csv(source, index=False)
    original_csv = source.read_bytes()
    previous = old_dir / "mol_rdkit.sdf"
    previous.write_text("previous results")
    created = []

    def search(**kwargs):
        assert source.read_bytes() == original_csv
        output = Path(kwargs["destination"]) / "mol_rdkit.sdf"
        output.write_text("new results")
        created.append(output)

    monkeypatch.setattr(module, "CSEARCH", search)
    monkeypatch.setattr(obj, "_collect_qdescp_csearch_files", lambda dest, files, df: files)
    for _ in range(2):
        files = obj.initial_csearch_run(tmp_path / "QDESCP", [str(source)])
        assert files == [str(created[-1])]
    assert len({file.parent for file in created}) == 2
    assert previous.read_text() == "previous results"
    assert source.read_bytes() == original_csv
    assert created[0].read_text() == "new results"


def test_multi_smiles_preparation_keeps_earlier_group_results(tmp_path):
    obj = search_runner()
    old_group = tmp_path / "sub"
    old_group.mkdir()
    previous = old_group / "descriptors.csv"
    previous.write_text("previous descriptors")
    source = old_group / "input.csv"
    pd.DataFrame({"code_name": ["mol"], "SMILES_sub": ["CO"]}).to_csv(source, index=False)
    original = source.read_bytes()
    groups = obj._prepare_multi_smiles_groups(source, tmp_path, [("SMILES_sub", "sub")])
    assert groups[0]["destination"] != old_group
    assert Path(groups[0]["csv"]).exists()
    assert previous.read_text() == "previous descriptors"
    assert source.read_bytes() == original
