"""Options must not share mutable state between calls or mutate caller input."""

import copy

import pytest

from aqme.argument_parser import set_options, var_dict


def test_default_lists_are_independent_across_calls():
    baseline = copy.deepcopy(var_dict)
    first, second = set_options({}), set_options({})
    first.constraints_atoms.append(7)
    first.nmr_atoms.clear()
    assert second.constraints_atoms == []
    assert second.nmr_atoms == [6, 1]
    assert var_dict == baseline


def test_explicit_nested_options_do_not_mutate_caller_or_other_calls():
    constraints = [[1, 2, 1.5]]
    first = set_options({"constraints_dist": constraints})
    second = set_options({"constraints_dist": constraints})
    first.constraints_dist[0][2] = 2.0
    assert second.constraints_dist == constraints == [[1, 2, 1.5]]


@pytest.mark.parametrize("key", ["PROGRAM", "Program", "pRoGrAm"])
def test_mixed_case_keyword_names_use_the_original_value(key):
    assert set_options({key: "xtb"}).program == "xtb"


def test_unknown_option_warning_retains_original_key_and_value(capsys):
    set_options({"UnknownOption": "original value"})
    warning = capsys.readouterr().out
    assert "UnknownOption" in warning and "original value" in warning
