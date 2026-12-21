"""Transition-state classification is independent of Hessian initialization."""

from types import SimpleNamespace

import pytest

from aqme.qcorr import qcorr
from aqme.qcorr_utils import _parse_gaussian_keywords


@pytest.mark.parametrize("route", [
    "B3LYP/6-31G(d) opt=ts freq",
    "B3LYP/6-31G(d) opt=(ts,readfc) freq",
    "B3LYP/6-31G(d) OPT=(CalcFC,TS,NoEigen) FREQ",
    "B3LYP/6-31G(d) opt(ts,calcall) freq",
    "B3LYP/6-31G(d) opt = ( TS , ReadFC ) freq",
    "B3LYP/6-31G(d) opt=qst2 freq",
    "B3LYP/6-31G(d) opt=(qst3,calcfc) freq",
])
def test_ts_requests_do_not_require_calcfc(route):
    data = {"metadata": {}}
    _parse_gaussian_keywords(route, data)
    assert data["metadata"]["ground or transition state"] == "transition_state"


@pytest.mark.parametrize("route", [
    "B3LYP/6-31G(d) opt freq",
    "B3LYP/6-31G(d) opt=(calcfc,tight) freq",
    "B3LYP/6-31G(d) opt=(truststep,maxstep=5) freq",
    "B3LYP/6-31G(d) TD=(nstates=10) freq",
])
def test_minima_and_unrelated_keywords_are_not_ts_requests(route):
    data = {"metadata": {}}
    _parse_gaussian_keywords(route, data)
    assert data["metadata"]["ground or transition state"] == "ground_state"


@pytest.mark.parametrize("frequencies,expected", [
    ([-100.0, 50.0], "none"),
    ([50.0, 100.0], "ts_no_imag_freq"),
    ([-100.0, -50.0], "extra_imag_freq"),
])
def test_ts_frequency_validation_uses_the_classification(frequencies, expected):
    obj = qcorr.__new__(qcorr)
    obj.args = SimpleNamespace(ifreq_cutoff=0)
    data = {
        "metadata": {}, "natom": 5, "scfenergies": [-100.0],
        "enthalpy": -3.0, "freeenergy": -3.1, "vibfreqs": frequencies,
    }
    _parse_gaussian_keywords("B3LYP/6-31G(d) opt=ts freq", data)
    tracking = {key: [] for key in ["File", "Energies", "Enthalpies", "Gibbs", "RO_constant"]}
    result = obj._analyze_imaginary_frequencies(tracking, data, ["C"] * 5, "ts", None)
    assert result == expected
