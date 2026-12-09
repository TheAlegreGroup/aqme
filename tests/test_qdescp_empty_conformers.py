"""One missing conformer ensemble must not discard the rest of a QDESCP batch."""

import importlib
from pathlib import Path
import shutil
from types import SimpleNamespace

import pandas as pd
import pytest
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.qdescp import qdescp


def runner():
    obj = qdescp.__new__(qdescp)
    obj.success = True
    messages = []
    obj.args = set_options({})
    obj.args.log = SimpleNamespace(write=messages.append, finalize=lambda: pytest.fail("A skipped molecule must not close the batch log"))
    return obj, messages


def write_sdf(path, smiles="CO"):
    with Chem.SDWriter(str(path)) as writer:
        writer.write(Chem.MolFromSmiles(smiles))


@pytest.mark.parametrize("bad_result", ["missing", "empty", "corrupt", "zero_atoms"])
def test_empty_csearch_results_are_skipped_while_duplicate_aliases_survive(tmp_path, monkeypatch, bad_result):
    obj, messages = runner()
    rows = [{"code_name": name, "generation_key": (key,), "metadata": {}}
            for name, key in [("bad", "bad"), ("good", "good"), ("alias", "good")]]
    monkeypatch.setattr(obj, "_get_qdescp_input_rows", lambda df: rows)
    bad = tmp_path / "bad_rdkit.sdf"
    if bad_result == "empty":
        bad.write_text("")
    elif bad_result == "corrupt":
        bad.write_text("broken\ninvalid structure\n$$$$\n")
    elif bad_result == "zero_atoms":
        write_sdf(bad, "")
    good = tmp_path / "good_rdkit.sdf"
    write_sdf(good)
    monkeypatch.setattr(obj, "_write_qdescp_alias_sdf", lambda source, target, metadata: shutil.copyfile(source, target))
    files = obj._collect_qdescp_csearch_files(tmp_path, [str(bad), str(good)], None)
    assert [obj._get_molecule_name(file) for file in files] == ["good", "alias"]
    assert any("no usable conformers for bad" in message for message in messages)
    assert Chem.SDMolSupplier(files[1])[0] is not None


def test_cmin_receives_only_nonempty_ensembles(tmp_path, monkeypatch):
    obj, messages = runner()
    module = importlib.import_module("aqme.qdescp")
    good, empty = tmp_path / "good.sdf", tmp_path / "empty.sdf"
    write_sdf(good)
    empty.write_text("")
    seen = []

    def cmin(**kwargs):
        seen.extend(kwargs['files'])
        destination = Path(kwargs['destination'])
        destination.mkdir()
        shutil.copyfile(good, destination / f"{good.stem}_xtb.sdf")

    monkeypatch.setattr(module, "CMIN", cmin)
    result = obj._run_qdescp_cmin([str(empty), str(good)], tmp_path, tmp_path / "optimized")
    assert seen == [str(good)]
    assert len(result) == 1
    assert any("empty.sdf" in message and "skipping" in message for message in messages)
    assert obj._run_qdescp_cmin([str(empty)], tmp_path, tmp_path / "unused") == []
    assert not (tmp_path / "unused").exists()


def controlled_descriptors(monkeypatch, tmp_path):
    module = importlib.import_module("aqme.qdescp")
    base = importlib.import_module("aqme.csearch.base")
    monkeypatch.setattr(module, "check_dependencies", lambda *args: None)
    monkeypatch.setattr(base, "check_dependencies", lambda *args: None)
    original_embed = base.csearch.embed_conf

    def embed(self, mol, *args):
        name = args[-1]
        return [] if name == "bad" else original_embed(self, mol, *args)

    monkeypatch.setattr(base.csearch, "embed_conf", embed)

    def geometries(self, file, name, ext):
        xyzs = []
        for index, mol in enumerate(Chem.SDMolSupplier(str(file), removeHs=False)):
            xyz = tmp_path / f"{name}_conf_{index + 1}.xyz"
            Chem.MolToXYZFile(mol, str(xyz))
            xyzs.append(str(xyz))
        return xyzs, [0] * len(xyzs), [1] * len(xyzs)

    monkeypatch.setattr(qdescp, "_get_conformer_data", geometries)
    monkeypatch.setattr(module, "calculate_morfeus_descriptors", lambda *args, **kwargs: {"total energy": -1.0, "HOMO": -5.0})
    monkeypatch.setattr(module, "get_rdkit_properties", lambda self, data, mol: data)
    monkeypatch.setattr(module, "collect_descp_lists", lambda: {
        "atom_props": [], "mol_props": ["HOMO"], "interpret_atoms": [], "denovo_atoms": [],
    })

    def assign(self, data, *args, **kwargs):
        data["prefixes_atom_prop"] = []
        return data

    monkeypatch.setattr(qdescp, "assign_atomic_properties", assign)

    def cmin(**kwargs):
        destination = Path(kwargs['destination'])
        destination.mkdir(parents=True, exist_ok=True)
        for source in kwargs['files']:
            shutil.copyfile(source, destination / f"{Path(source).stem}_xtb.sdf")

    monkeypatch.setattr(module, "CMIN", cmin)


@pytest.mark.parametrize("optimize", [False, True])
def test_failed_rdkit_embedding_does_not_stop_csv_descriptor_workflow(tmp_path, monkeypatch, capsys, optimize):
    monkeypatch.chdir(tmp_path)
    controlled_descriptors(monkeypatch, tmp_path)
    source = tmp_path / "input.csv"
    pd.DataFrame({'code_name': ['bad', 'good'], 'SMILES': ['CCO', 'CO'], 'target': [9, 2]}).to_csv(source, index=False)
    original = source.read_bytes()
    obj = qdescp(input=str(source), destination=str(tmp_path / "QDESCP"), geom_opt=optimize, nprocs=2, sample=1, auto_sample=False)
    assert obj.success
    for level in ('full', 'denovo', 'interpret'):
        data = pd.read_csv(tmp_path / f"AQME-ROBERT_{level}_input.csv")
        assert data['code_name'].tolist() == ['good']
        assert data['target'].tolist() == [2]
        assert data['HOMO'].tolist() == [-5.0]
    assert 'no usable conformers for bad' in capsys.readouterr().out
    assert source.read_bytes() == original


def test_whole_empty_smiles_column_does_not_stop_remaining_columns(tmp_path, monkeypatch):
    obj, messages = runner()
    obj.args.geom_opt = True
    obj.args.boltz = True
    obj.args.robert = True
    obj.args.initial_dir = tmp_path
    source = tmp_path / 'multi.csv'
    pd.DataFrame({'code_name': ['row'], 'SMILES_a': ['CCO'], 'SMILES_b': ['CO']}).to_csv(source, index=False)
    good = tmp_path / 'good.sdf'
    write_sdf(good)
    visited = []
    monkeypatch.setattr(obj, 'initial_csearch_run', lambda destination, files, **kwargs: [] if destination.name == 'a' else [str(good)])
    monkeypatch.setattr(obj, '_run_qdescp_cmin', lambda files, destination, **kwargs: files)
    monkeypatch.setattr(obj, 'qdescp_descriptor_workflow', lambda files, destination, *args: visited.append(destination.name))
    obj.qdescp_multi_smiles_workflow(str(source), tmp_path / 'QDESCP', tmp_path / 'boltz', [], [('SMILES_a', 'a'), ('SMILES_b', 'b')])
    assert visited == ['b']
    assert not obj.success
    assert pd.read_csv(tmp_path / 'AQME-ROBERT_full_multi.csv').empty
    assert any('Excluding rows' in message for message in messages)


def test_partial_multi_smiles_merge_excludes_only_incomplete_rows(tmp_path):
    obj, messages = runner()
    obj.args.robert = True
    obj.args.initial_dir = tmp_path
    source = tmp_path / 'multi.csv'
    pd.DataFrame({'code_name': ['bad', 'good'], 'SMILES_a': ['CCO', 'CO'], 'SMILES_b': ['C', 'CC']}).to_csv(source, index=False)
    groups = obj._prepare_multi_smiles_groups(source, tmp_path / 'QDESCP', [('SMILES_a', 'a'), ('SMILES_b', 'b')])
    for group in groups:
        codes = group['row_codes'][-1:] if group['suffix'] == 'a' else group['row_codes']
        for level in ('full', 'denovo', 'interpret'):
            path = group['destination'] / f"AQME-ROBERT_{level}_{Path(group['csv']).name}"
            pd.DataFrame({'code_name': codes, 'HOMO': [-5.0] * len(codes)}).to_csv(path, index=False)
    obj._merge_multi_smiles_outputs(source, groups)
    for level in ('full', 'denovo', 'interpret'):
        result = pd.read_csv(tmp_path / f'AQME-ROBERT_{level}_multi.csv')
        assert result['code_name'].tolist() == ['good']
        assert result['HOMO_a'].tolist() == [-5.0]
        assert result['HOMO_b'].tolist() == [-5.0]
    assert obj.success


def test_all_rows_without_conformers_end_cleanly_with_failure_status(tmp_path, monkeypatch):
    obj, messages = runner()
    source = tmp_path / 'empty.csv'
    pd.DataFrame({'code_name': ['bad'], 'SMILES': ['CCO']}).to_csv(source, index=False)
    monkeypatch.setattr(obj, 'initial_xtb_check', lambda: [str(source)])
    monkeypatch.setattr(obj, 'initial_csearch_run', lambda *args: [])
    obj.qdescp_xtb_workflow(tmp_path / 'boltz', tmp_path / 'QDESCP', [])
    assert not obj.success


def test_csv_postprocessing_does_not_fill_missing_values_from_same_smiles(tmp_path):
    obj, _ = runner()
    obj.args.initial_dir = tmp_path
    source = tmp_path / 'input.csv'
    pd.DataFrame({'code_name': ['failed', 'missing_atom', 'good'], 'SMILES': ['CO'] * 3}).to_csv(source, index=False)
    obj.args.csv_name = str(source)
    for level in ('full', 'denovo', 'interpret'):
        path = tmp_path / f'AQME-ROBERT_{level}_input.csv'
        pd.DataFrame({'code_name': ['good', 'missing_atom'], 'SMILES': ['CO'] * 2,
                      'HOMO': [-5.0, -6.0], 'atom_charge': [0.2, float('nan')]}).to_csv(path, index=False)
    obj.process_aqme_csv('ROBERT')
    for level in ('full', 'denovo', 'interpret'):
        result = pd.read_csv(tmp_path / f'AQME-ROBERT_{level}_input.csv')
        assert result['code_name'].tolist() == ['missing_atom', 'good']
        assert pd.isna(result['atom_charge'][0])
        assert result['HOMO'].tolist() == [-6.0, -5.0]


@pytest.mark.parametrize('boltzmann', [False, True])
def test_all_empty_smiles_groups_report_failure_without_aborting(tmp_path, monkeypatch, boltzmann):
    obj, _ = runner()
    obj.args.geom_opt = True
    obj.args.boltz = boltzmann
    obj.args.initial_dir = tmp_path
    source = tmp_path / 'empty_groups.csv'
    pd.DataFrame({'code_name': ['bad'], 'SMILES_a': ['CCO'], 'SMILES_b': ['CO']}).to_csv(source, index=False)
    monkeypatch.setattr(obj, 'initial_csearch_run', lambda *args, **kwargs: [])
    monkeypatch.setattr(obj, '_run_qdescp_cmin', lambda *args, **kwargs: pytest.fail('CMIN must not run an empty group'))
    monkeypatch.setattr(obj, 'qdescp_descriptor_workflow', lambda *args: pytest.fail('Descriptors must not run an empty group'))
    obj.qdescp_multi_smiles_workflow(str(source), tmp_path / 'QDESCP', tmp_path / 'boltz', [], [('SMILES_a', 'a'), ('SMILES_b', 'b')])
    assert not obj.success
