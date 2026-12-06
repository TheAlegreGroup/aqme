"""Rejected calculations must never become duplicate references."""

import copy
import importlib
import json
from types import SimpleNamespace

import pytest

from aqme.argument_parser import set_options
from aqme.qcorr import qcorr


def calculation():
    return {
        "natom": 5, "atomnos": [6, 1, 1, 1, 1],
        "atomcoords": [[[0.0, 0.0, 0.0]] * 5],
        "scfenergies": [-100.0], "enthalpy": -3.0, "freeenergy": -3.1,
        "rotational": {"rotational constants": [1.0, 2.0, 3.0]},
        "vibfreqs": [100.0, 200.0], "opt times converged": 2,
        "metadata": {"ground or transition state": "ground_state",
                     "QM program": "Gaussian", "keywords line": "opt freq"},
    }


def tracking():
    return {key: [] for key in ["File", "Energies", "Enthalpies", "Gibbs", "RO_constant"]}


@pytest.mark.parametrize("rejection", [
    "extra_imag_freq", "freq_no_conv", "ts_no_imag_freq", "isomerization", "spin_contaminated",
])
def test_only_fully_accepted_calculations_can_reject_later_duplicates(tmp_path, monkeypatch, rejection):
    module = importlib.import_module("aqme.qcorr")
    obj = qcorr.__new__(qcorr)
    obj.args = set_options({"freq_conv": "opt=(calcfc,maxstep=5)"})
    obj.args.w_dir_main = tmp_path
    obj.args.resume_qcorr = False
    obj.args.log = SimpleNamespace(write=lambda message: None)
    obj.args.isom_type = "test" if rejection == "isomerization" else None
    errors = []

    def initial(file, name):
        data = calculation()
        error = "none"
        if name == "rejected":
            if rejection == "extra_imag_freq":
                data["vibfreqs"] = [-100.0, 200.0]
            elif rejection == "freq_no_conv":
                data["opt times converged"] = 1
            elif rejection == "ts_no_imag_freq":
                data["metadata"]["ground or transition state"] = "transition_state"
            elif rejection == "spin_contaminated":
                error = rejection
        return "normal", error, data, file

    def organize(file, termination, error, terms):
        errors.append(error)
        return terms, tmp_path

    monkeypatch.setattr(obj, "cclib_init", initial)
    monkeypatch.setattr(obj, "organize_outputs", organize)
    monkeypatch.setattr(obj, "_handle_input_file_movement", lambda *args: None)
    monkeypatch.setattr(obj, "qcorr_fixing", lambda *args: None)
    monkeypatch.setattr(obj, "_apply_frequency_fixes", lambda error, data, coords: (coords, data))
    monkeypatch.setattr(obj, "analyze_isom", lambda file, coords, atoms, error:
                        "isomerization" if file == "rejected.log" else error)
    monkeypatch.setattr(module, "move_file", lambda *args: None)

    refs = tracking()
    obj._process_single_file("rejected.log", "rejected", {}, refs, None)
    assert errors == [rejection]
    assert refs["File"] == []
    obj._process_single_file("accepted.log", "accepted", {}, refs, None)
    assert errors[-1] == "none"
    assert refs["File"] == ["accepted"]
    obj._process_single_file("duplicate.log", "duplicate", {}, refs, None)
    assert errors[-1] == "duplicate_calc"
    assert refs["File"] == ["accepted"]


def test_previous_successes_are_not_repeated_in_the_reference_cache(tmp_path):
    obj = qcorr.__new__(qcorr)
    obj.args = SimpleNamespace(resume_qcorr=False, w_dir_main=tmp_path)
    success = tmp_path / "success" / "json_files"
    success.mkdir(parents=True)
    (success / "accepted.json").write_text(json.dumps(calculation()))
    refs = tracking()
    obj._load_previous_success_data(refs, "none")
    first = copy.deepcopy(refs)
    obj._load_previous_success_data(refs, "none")
    assert refs == first
    assert len(refs["File"]) == 1
