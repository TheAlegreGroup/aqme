"""ORCA processor directives must not be duplicated or truncate processor counts."""

import pytest

from aqme.argument_parser import set_options
from aqme.qprep import qprep
from aqme.qcorr_utils import _parse_orca_keywords


@pytest.mark.parametrize("keywords", ["HF pal2", "HF PAL16", "HF Pal128", "%pal nprocs 16 end\nHF", "%PAL\n nprocs 2\nend\nHF"])
def test_existing_parallel_directive_prevents_default_block(keywords):
    obj = qprep.__new__(qprep)
    obj.args = set_options({"program": "orca", "nprocs": 8, "qm_input": keywords})
    assert obj._has_pal_directive()
    header = obj.get_header({"name": "mol", "charge": 0, "mult": 1})
    assert "%pal nprocs 8 end" not in header.lower()
    assert keywords in header


@pytest.mark.parametrize("keywords", ["HF def2-SVP", "HF # pal16 is a comment", "HF\n# %pal nprocs 2 end", "HF PALINDROME"])
def test_unrelated_or_commented_text_does_not_disable_default_block(keywords):
    obj = qprep.__new__(qprep)
    obj.args = set_options({"program": "orca", "nprocs": 8, "qm_input": keywords})
    assert not obj._has_pal_directive()
    assert obj.get_header({"name": "mol", "charge": 0, "mult": 1}).count("%pal nprocs 8 end") == 1


@pytest.mark.parametrize("keywords", ["optts pal16", "pal16 optts"])
def test_qcorr_reads_complete_processor_count_in_ts_keywords(keywords):
    data = {"metadata": {}}
    _parse_orca_keywords(keywords, data)
    assert data["metadata"]["processors"] == "16"
    assert data["metadata"]["ground or transition state"] == "transition_state"
