"""The torsion limit must skip embedding instead of only logging a warning."""

import importlib
from types import SimpleNamespace

import pytest
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.csearch import csearch


@pytest.mark.parametrize("count,limit,skip", [(2, 1, True), (1, 1, False), (2, 0, False)])
def test_torsion_limit_is_checked_before_sampling_and_embedding(monkeypatch, count, limit, skip):
    module = importlib.import_module("aqme.csearch.base")
    obj = csearch.__new__(csearch)
    obj.args = set_options({"max_torsions": limit, "auto_sample": True})
    obj.args.log = SimpleNamespace(write=lambda message: None)
    mol = Chem.MolFromSmiles("CCCCC")
    monkeypatch.setattr(module, "getDihedralMatches", lambda *args: [(0, 1, 2, 3)] * count)

    def sample(*args):
        assert not skip, "Skipped structures must not be sampled"
        return 2

    def embed(*args):
        assert not skip, "Skipped structures must not be embedded"
        return [0]

    monkeypatch.setattr(obj, "auto_sampling", sample)
    monkeypatch.setattr(obj, "embed_conf", embed)
    monkeypatch.setattr(obj, "_resolve_forcefield_for_mol", lambda *args: "MMFF")
    monkeypatch.setattr(obj, "min_after_embed", lambda *args, **kwargs: (1, [mol]))
    result = obj.rdkit_to_sdf(mol=mol, name="mol", csearch_file="unused.sdf", charge=0, mult=1,
        coord_Map={}, alg_Map=[], mol_template=None, smi="CCCCC", geom=[], original_atn=[],
        metal_atoms=[], metal_idx=[], metal_sym=[], csearch_nprocs=1, sample=2)
    assert result == ((-1, None) if skip else (1, mol))


def test_real_csearch_skips_flexible_molecule_without_writing_conformers(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    destination = tmp_path / "conformers"
    csearch(smi="CCCCCCCC", name="flexible", max_torsions=1, sample=2, auto_sample=False,
            nprocs=1, destination=str(destination))
    assert not list(destination.glob("*.sdf"))
    assert "Too many torsions" in capsys.readouterr().out
