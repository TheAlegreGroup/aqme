"""QCORR NMR JSON must be usable without changing input files or units."""

import json
from pathlib import Path
from types import SimpleNamespace

import cclib
import numpy as np
import pandas as pd
import pytest

from aqme.argument_parser import set_options
from aqme.qcorr_utils import get_json_data
from aqme.qdescp import qdescp
from aqme.qdescp_utils import get_boltz_props_nmr, get_chemical_shifts


def runner(files, experiment=None):
    obj = qdescp.__new__(qdescp)
    obj.args = set_options({"program": "nmr", "files": files, "nmr_experim": experiment,
                            "nmr_slope": [-1.0, -1.0], "nmr_intercept": [200.0, 30.0]})
    obj.messages = []
    obj.args.log = SimpleNamespace(write=obj.messages.append, finalize=lambda: None)
    return obj


def flat(energy=-100.0, carbon=100.0, hydrogen=20.0):
    return {"atomnos": [6, 1], "scfenergies": [energy], "nmrtensors": {
        "0": {"isotropic": carbon}, "1": {"total": np.diag([hydrogen] * 3).tolist()},
    }}


def legacy(energy=-100.0, carbon=100.0, hydrogen=20.0):
    return {"atoms": {"elements": {"number": [6, 1]}},
            "optimization": {"scf": {"scf energies": [energy]}},
            "properties": {"NMR": {"NMR isotopic tensors": [carbon, hydrogen]}}}


@pytest.mark.parametrize("factory", [flat, legacy])
def test_json_layouts_give_identical_shifts(factory):
    assert get_chemical_shifts(factory(), [6, 1], [-1, -1], [200, 30]) == {0: 100.0, 1: 10.0}


def test_scf_energies_are_converted_from_ev_and_inputs_remain_unchanged(tmp_path):
    paths = []
    for i, data in enumerate([flat(), legacy(-99.97, 80.0, 10.0)]):
        path = tmp_path / f"mol_conf_{i}.json"
        path.write_text(json.dumps(data))
        paths.append(str(path))
    original = [Path(path).read_bytes() for path in paths]
    obj = runner(paths)
    obj.qdescp_nmr_workflow(tmp_path / "boltz")
    result = json.loads((tmp_path / "boltz/mol_boltz.json").read_text())["NMR Chemical Shifts"]
    upper_population = np.exp(-0.03 / (8.617333262145e-5 * 298.15))
    upper_population /= 1 + upper_population
    assert result["0"] == pytest.approx(100 + 20 * upper_population, abs=1e-5)
    assert result["1"] == pytest.approx(10 + 10 * upper_population, abs=1e-5)
    assert [Path(path).read_bytes() for path in paths] == original


def test_all_supplied_families_are_processed_without_globbing_extra_conformers(tmp_path):
    paths = []
    for name in ["mol", "mol_extra"]:
        path = tmp_path / f"{name}_conf_0.json"
        path.write_text(json.dumps(flat()))
        paths.append(str(path))
    (tmp_path / "mol_conf_99.json").write_text(json.dumps(flat(-1000, -500, -500)))
    experiment = tmp_path / "experimental.csv"
    pd.DataFrame({"code_name": ["mol", "mol_extra"], "atom_idx": [1, 2],
                  "experimental_ppm": [100, 10]}).to_csv(experiment, index=False)
    obj = runner(paths, str(experiment))
    obj.qdescp_nmr_workflow(tmp_path / "boltz")
    for name in ["mol", "mol_extra"]:
        data = json.loads((tmp_path / f"boltz/{name}_boltz.json").read_text())
        assert data["NMR Chemical Shifts"] == {"0": 100.0, "1": 10.0}
        predictions = pd.read_csv(tmp_path / f"experimental_{name}_predicted.csv")
        assert predictions["code_name"].tolist() == [name]
        assert predictions["error_boltz"].tolist() == [0.0]
    assert not (tmp_path / "experimental_predicted.csv").exists()


def test_missing_energy_is_excluded_and_missing_shielding_stays_missing(tmp_path):
    paths = []
    second = flat()
    second["nmrtensors"]["1"] = {"isotropic": None}
    for i, data in enumerate([flat(), second, flat(None, -999, -999)]):
        path = tmp_path / f"mol_conf_{i}.json"
        path.write_text(json.dumps(data))
        paths.append(str(path))
    obj = runner(paths)
    result = get_boltz_props_nmr(paths, "mol", tmp_path, obj, ["NMR Chemical Shifts"],
                               [6, 1], [-1, -1], [200, 30])
    assert result["NMR Chemical Shifts"][0] == 100.0
    assert np.isnan(result["NMR Chemical Shifts"][1])
    assert any("Skipping NMR conformer" in message for message in obj.messages)


def test_different_atom_orders_are_rejected(tmp_path):
    paths = []
    second = flat()
    second["atomnos"] = [1, 6]
    for i, data in enumerate([flat(), second]):
        path = tmp_path / f"mol_conf_{i}.json"
        path.write_text(json.dumps(data))
        paths.append(str(path))
    obj = runner(paths)
    obj.qdescp_nmr_workflow(tmp_path / "boltz")
    assert any("different atom identities" in message for message in obj.messages)
    assert not (tmp_path / "boltz/mol_boltz.json").exists()


def test_actual_gaussian_output_survives_qcorr_json_to_nmr(tmp_path, monkeypatch):
    fixture = Path(__file__).resolve().parents[1] / "Example_workflows/QCORR_processing_QM_outputs/QCORR_1/MeOH_NMR.log"
    output = tmp_path / "methanol_conf_0.log"
    output.write_bytes(fixture.read_bytes())
    monkeypatch.chdir(tmp_path)
    data = cclib.io.ccread(str(output)).getattributes()
    obj = runner([])
    obj.args.w_dir_main = tmp_path
    data = get_json_data(obj, str(output), data)
    assert data["nmrtensors"][0]["isotropic"] == 136.4123
    assert len(data["nmrtensors"]) == data["natom"] == 6
    obj.args.files = [str(output.with_suffix('.json'))]
    obj.qdescp_nmr_workflow(tmp_path / "boltz")
    result = json.loads((tmp_path / "boltz/methanol_boltz.json").read_text())
    assert result["NMR Chemical Shifts"]["0"] == pytest.approx(200 - 136.4123)
