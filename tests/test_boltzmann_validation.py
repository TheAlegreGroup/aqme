"""Missing energies and descriptors must not create fabricated averages."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from aqme.qdescp import qdescp
from aqme.qdescp_utils import (
    average_prop_atom, average_prop_atom_nmr, average_prop_mol,
    full_level_boltz, get_boltz,
)


def test_finite_energies_retain_normalized_shift_invariant_weights():
    energies = np.array([-10.0, -9.999, -9.998])
    weights = get_boltz(energies)
    assert sum(weights) == pytest.approx(1.0)
    assert weights[0] > weights[1] > weights[2] > 0
    assert get_boltz(energies + 10) == pytest.approx(weights)


@pytest.mark.parametrize("invalid", [None, "invalid", float("nan"), float("inf"), -float("inf")])
def test_invalid_energy_has_exactly_zero_population(invalid):
    assert get_boltz([-10.0, invalid]) == [1.0, 0.0]
    assert get_boltz([invalid, -10.0]) == [0.0, 1.0]
    with pytest.raises(ValueError, match="No finite conformer energies"):
        get_boltz([invalid, invalid])


def test_empty_and_widely_separated_energies():
    assert get_boltz([]) == []
    assert get_boltz([-1e308, 1e308]) == [1.0, 0.0]


@pytest.mark.parametrize("average", [average_prop_atom, average_prop_mol])
@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf")])
def test_missing_scalar_is_not_zero_filled_or_silently_renormalized(average, invalid):
    assert np.isnan(average([0.5, 0.5], [10.0, invalid]))
    assert average([1.0, 0.0], [10.0, invalid]) == 10.0


@pytest.mark.parametrize("average", [average_prop_atom, average_prop_atom_nmr])
def test_atomic_missing_values_propagate_per_component(average):
    result = average([0.5, 0.5], [[10.0, 20.0], [None, 40.0]])
    assert np.isnan(result[0])
    assert result[1] == 30.0
    np.testing.assert_allclose(average([1.0, 0.0], [[10.0, 20.0], None]), [10.0, 20.0])


@pytest.mark.parametrize("weights", [[0.0, 0.0], [-1.0, 2.0], [float("nan"), 1.0], [1.0]])
def test_invalid_populations_do_not_produce_an_average(weights):
    assert np.isnan(average_prop_mol(weights, [10.0, 20.0]))


def test_finite_property_averages_remain_unchanged():
    assert average_prop_mol([0.2, 0.8], [10.0, 20.0]) == 18.0
    np.testing.assert_allclose(average_prop_atom([0.2, 0.8], [[1.0, 2.0], [3.0, 4.0]]), [2.6, 3.6])


def test_excluded_conformers_do_not_require_descriptor_fields(tmp_path):
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    good.write_text(json.dumps({"HOMO": 10.0, "Partial charge": [1.0, 2.0]}))
    bad.write_text("{}")
    result = full_level_boltz(
        {"mol_props": ["HOMO"], "atom_props": ["Partial charge"]},
        [str(good), str(bad)], [-1.0, None], [], {},
    )
    assert result["HOMO"] == 10.0
    np.testing.assert_allclose(result["Partial charge"], [1.0, 2.0])


def test_no_finite_energies_skips_boltzmann_output(tmp_path):
    path = tmp_path / "mol_conf_0.json"
    path.write_text('{"total energy": null}')
    obj = qdescp.__new__(qdescp)
    messages = []
    obj.args = SimpleNamespace(log=SimpleNamespace(write=messages.append))
    obj._boltz_code_names = {}
    obj.get_boltz_props([str(path)], "mol", tmp_path, "xtb", {}, [], None, [])
    assert not (tmp_path / "mol_boltz.json").exists()
    assert obj._boltz_code_names == {}
    assert any("No finite conformer energies" in message for message in messages)
