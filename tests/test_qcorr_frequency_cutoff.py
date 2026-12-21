"""QCORR must use the diagnostic cutoff when correcting imaginary modes."""

from types import SimpleNamespace

import numpy as np
import pytest

from aqme.qcorr import qcorr


def runner(cutoff):
    obj = qcorr.__new__(qcorr)
    obj.args = SimpleNamespace(ifreq_cutoff=cutoff, amplitude_ifreq=0.2)
    return obj


@pytest.mark.parametrize("cutoff", [50, -50])
def test_minimum_displaces_only_modes_strictly_below_cutoff(cutoff):
    obj = runner(cutoff)
    data = {"vibfreqs": [-100, -50, -10, 100], "natom": 1,
            "vibdisps": [[[1, 0, 0]], [[0, 1, 0]], [[0, 0, 1]], [[1, 1, 1]]],
            "metadata": {"ground or transition state": "ground_state"}}
    assert obj._analyze_imaginary_frequencies({}, data, ["C"], "mol", [[0, 0, 0]]) == "extra_imag_freq"
    np.testing.assert_allclose(obj.fix_imag_freqs(data, [[0.0, 0.0, 0.0]]), [[0.2, 0.0, 0.0]])


def test_transition_state_keeps_most_negative_mode_even_when_unsorted():
    obj = runner(50)
    data = {"vibfreqs": [-80, -400, -10], "natom": 1,
            "vibdisps": [[[1, 0, 0]], [[0, 1, 0]], [[0, 0, 1]]],
            "metadata": {"ground or transition state": "transition_state"}}
    np.testing.assert_allclose(obj.fix_imag_freqs(data, [[0.0, 0.0, 0.0]]), [[0.2, 0.0, 0.0]])


@pytest.mark.parametrize("target,expected", [("ground_state", "none"), ("transition_state", "ts_no_imag_freq")])
def test_ignored_modes_do_not_trigger_geometry_displacement(target, expected):
    obj = runner(50)
    data = {"vibfreqs": [-10, 20], "natom": 1, "vibdisps": [[[1, 1, 1]], [[1, 1, 1]]],
            "metadata": {"ground or transition state": target}}
    assert obj._analyze_imaginary_frequencies({}, data, ["C"], "mol", [[0, 0, 0]]) == expected
    assert obj.fix_imag_freqs(data, [[0.0, 0.0, 0.0]]) == [[0.0, 0.0, 0.0]]
