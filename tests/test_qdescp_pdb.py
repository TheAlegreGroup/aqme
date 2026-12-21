"""PDB inputs must reach CMIN and descriptor workers as readable SDFs."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.qdescp import qdescp
from aqme.utils import load_sdf


@pytest.mark.parametrize("geom_opt", [False, True])
def test_pdb_workflow_normalizes_input_and_preserves_geometry(tmp_path, monkeypatch, geom_opt):
    obj = qdescp.__new__(qdescp)
    obj.args = set_options({"program": "xtb", "geom_opt": geom_opt})
    obj.args.log = SimpleNamespace(write=lambda message: None)
    source = tmp_path / "molecule.PDB"
    reference = Path(__file__).parent / "csearch_input" / "pentane_pdb.pdb"
    source.write_bytes(reference.read_bytes())
    source_bytes = source.read_bytes()
    existing_sdf = source.with_suffix(".sdf")
    existing_sdf.write_text("user's existing SDF")
    original_mol = Chem.MolFromPDBFile(str(source), removeHs=False)
    seen = []

    def check_inputs(files, destination, *args):
        assert len(files) == 1 and Path(files[0]).suffix == ".sdf"
        assert Path(files[0]).parent != source.parent
        mol = load_sdf(files[0])[0]
        assert mol.GetNumAtoms() == original_mol.GetNumAtoms()
        assert mol.GetNumBonds() == original_mol.GetNumBonds()
        np.testing.assert_allclose(
            mol.GetConformer().GetPositions(), original_mol.GetConformer().GetPositions(), atol=1e-4
        )
        # Exercise the descriptor geometry and charge/multiplicity loader too.
        xyzs, charges, mults = obj._get_conformer_data(files[0], "molecule", "sdf")
        assert len(xyzs) == len(charges) == len(mults) == 1
        seen.append(Path(files[0]))
        return files

    monkeypatch.setattr(obj, "initial_xtb_check", lambda: [str(source)])
    monkeypatch.setattr(obj, "_run_qdescp_cmin", check_inputs)
    monkeypatch.setattr(obj, "qdescp_descriptor_workflow", check_inputs)
    obj.qdescp_xtb_workflow(tmp_path / "boltz", tmp_path / "QDESCP", [])
    assert len(seen) == 1 + int(geom_opt)
    assert all(not path.exists() for path in seen)
    assert source.read_bytes() == source_bytes
    assert existing_sdf.read_text() == "user's existing SDF"


def test_failed_pdb_conversion_stops_before_cmin(tmp_path, monkeypatch):
    module = importlib.import_module("aqme.qdescp")
    obj = qdescp.__new__(qdescp)
    messages = []
    obj.args = set_options({"program": "xtb", "geom_opt": True})
    obj.args.log = SimpleNamespace(write=messages.append, finalize=lambda: None)
    source = tmp_path / "broken.pdb"
    source.write_text("invalid PDB")
    outputs = []

    def fail(command, **kwargs):
        outputs.append(Path(command[-1][2:]))
        raise module.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(module.subprocess, "run", fail)
    monkeypatch.setattr(obj, "initial_xtb_check", lambda: [str(source)])
    monkeypatch.setattr(obj, "_run_qdescp_cmin", lambda *args: pytest.fail("CMIN must not start"))
    with pytest.raises(SystemExit):
        obj.qdescp_xtb_workflow(tmp_path / "boltz", tmp_path / "QDESCP", [])
    assert "Could not convert PDB input" in "".join(messages)
    assert all(not path.parent.exists() for path in outputs)
    assert source.read_text() == "invalid PDB"
