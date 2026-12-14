"""One SDF must use the shared descriptor pool without racing CMIN SDF writes."""

import importlib
import json
from pathlib import Path
import threading

import pytest
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.qdescp import PropertyCalculator, qdescp
from aqme.utils import Logger, load_sdf


@pytest.mark.parametrize("workers", [1, 3])
def test_single_sdf_parallelism_preserves_geometry_records_and_averages(tmp_path, monkeypatch, workers):
    module = importlib.import_module("aqme.qdescp")
    source = tmp_path / "molecule.sdf"
    with Chem.SDWriter(str(source)) as writer:
        for index in range(3):
            mol = Chem.MolFromSmiles("CO")
            conf = Chem.Conformer(2)
            conf.SetAtomPosition(0, (index, 0, 0))
            conf.SetAtomPosition(1, (index + 1.4, 0, 0))
            mol.AddConformer(conf)
            mol.SetProp("record", str(index))
            writer.write(mol)
    original = source.read_bytes()
    destination = tmp_path / "QDESCP"
    destination.mkdir()
    boltz = destination / "boltz"
    boltz.mkdir()
    obj = qdescp.__new__(qdescp)
    obj.success = True
    obj.args = set_options({"program": "xtb", "geom_opt": False, "nprocs": workers,
                            "boltz": False, "destination": str(destination)})
    obj.args.initial_dir = tmp_path
    obj.args.log = Logger(tmp_path / "parallel", "run")
    obj.property_calc = PropertyCalculator(obj.args)
    barrier = threading.Barrier(3, timeout=5) if workers == 3 else None

    def geometries(*args):
        paths = []
        for index, mol in enumerate(load_sdf(source)):
            path = tmp_path / f"molecule_conf_{index + 1}.xyz"
            Chem.MolToXYZFile(mol, str(path))
            paths.append(str(path))
        return paths, [0] * 3, [1] * 3

    def descriptors(xyz, *args, **kwargs):
        # All preserved geometries must already be saved before any reader starts.
        saved = load_sdf(tmp_path / "CMIN" / "molecule.sdf")
        assert [mol.GetProp("record") for mol in saved] == ["0", "1", "2"]
        if barrier is not None:
            barrier.wait()
        return {"total energy": -1.0, "HOMO": float(Path(xyz).stem.rsplit('_', 1)[1]) - 1}

    def assign(data, *args, **kwargs):
        data["prefixes_atom_prop"] = []
        return data

    props = {"atom_props": [], "mol_props": ["HOMO"], "interpret_atoms": [], "denovo_atoms": []}
    monkeypatch.setattr(obj, "_get_conformer_data", geometries)
    monkeypatch.setattr(module, "calculate_morfeus_descriptors", descriptors)
    monkeypatch.setattr(module, "collect_descp_lists", lambda: props.copy())
    monkeypatch.setattr(obj, "assign_atomic_properties", assign)
    obj.qdescp_descriptor_workflow([str(source)], destination, boltz, [])
    assert obj.success
    assert len(obj._conformer_results["molecule"]) == 3
    obj.get_boltz_props(obj._find_conformer_jsons(destination, "molecule"), "molecule", boltz, "xtb", props.copy(), [], None, [])
    assert json.loads((boltz / "molecule_boltz.json").read_text())["HOMO"] == pytest.approx(1.0)
    assert source.read_bytes() == original
    obj.args.log.finalize()
