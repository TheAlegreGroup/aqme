"""Short or incomplete quantum chemistry outputs must not cause index errors."""

import importlib
from types import SimpleNamespace

import pytest

from aqme.qcorr import qcorr
from aqme.qcorr_utils import (
    _detect_qm_program, _extract_gaussian_keywords, _extract_orca_keywords,
    _extract_gaussian_metadata, _extract_orca_metadata,
)
from aqme.qprep import QM_coords


@pytest.mark.parametrize("lines", [[], ["Cite this work as:\n"], ["Cite this work as:\n", " Gaussian 16,\n", "**********\n"], ["* O   R   C   A *\n"], ["* O   R   C   A *\n", "Program Version\n"]])
def test_program_detection_handles_short_headers(lines):
    assert isinstance(_detect_qm_program(lines), dict)


@pytest.mark.parametrize("extract,lines", [(_extract_gaussian_keywords, [" # opt freq\n"]), (_extract_orca_keywords, ["| 1> ! HF\n"])])
def test_keyword_reader_handles_eof_without_terminator(extract, lines):
    assert extract(lines, 0).strip()


@pytest.mark.parametrize("line", [" %nprocs=", " Standard basis:", " SCF Done:", " ExpMin=", " # opt"])
def test_gaussian_metadata_handles_incomplete_fields(line):
    _extract_gaussian_metadata({"metadata": {}}, [line])


@pytest.mark.parametrize("line", [" | 1> %pal", " | 1> %pal nprocs", " | 1> %maxcore", " | 1> ! pal", "FINAL SINGLE POINT ENERGY"])
def test_orca_metadata_handles_incomplete_fields(line):
    _extract_orca_metadata({"metadata": {}}, [line])


@pytest.mark.parametrize("lines,expected", [([], "not_specified"), (["SCF Error"], "SCFerror"), (["Atomic number out of range"], "atomicbasiserror"), (["Normal termination"], "sp_calc")])
def test_short_error_tail_is_classified_without_negative_indexing(lines, expected):
    obj = qcorr.__new__(qcorr)
    _, error, _ = obj._detect_basis_scf_errors(lines, "other", "not_specified", {"metadata": {}})
    assert error == expected


def orientation(rows):
    return ["Standard orientation:\n", "---\n", "head\n", "head\n", "---\n", *rows]


def test_gaussian_uses_last_complete_geometry_before_truncated_block():
    good = ["1 6 0 1.0 0.0 0.0\n", "2 1 0 0.0 1.0 0.0\n"]
    lines = orientation(good) + orientation(["1 6 0 9.0\n"])
    assert QM_coords(lines, -1, 2, "gaussian", "") == (["C", "H"], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


@pytest.mark.parametrize("rows", [[], ["1 6 0 1.0\n"], ["1 6 0 nan 0 0\n"]])
def test_incomplete_gaussian_geometry_returns_no_coordinates(rows):
    assert QM_coords(orientation(rows), -1, 1, "gaussian", "") == ([], [])


@pytest.mark.parametrize("problem", [None, IndexError, StopIteration, ValueError])
def test_cclib_parse_failures_are_reported_as_no_data(tmp_path, monkeypatch, problem):
    module = importlib.import_module("aqme.qcorr")
    obj = qcorr.__new__(qcorr)
    obj.args = SimpleNamespace(initial_dir=tmp_path, log=SimpleNamespace(write=lambda message: None))
    source = tmp_path / "truncated.log"
    source.write_text("partial output")

    def parse():
        raise problem("truncated parser input")

    monkeypatch.setattr(module.cclib.io, "ccopen", lambda file: None if problem is None else SimpleNamespace(parse=parse))
    termination, error, _, _ = obj.cclib_gen(str(source), "truncated")
    assert (termination, error) == ("other", "no_data")
