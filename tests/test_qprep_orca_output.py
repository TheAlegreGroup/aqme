"""ORCA output geometries must be usable as new Gaussian and ORCA inputs."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
from cclib.io import ccread

from aqme.qprep import QM_coords, qprep
from aqme.utils import periodic_table


def coordinate_block(x, unit="ANGSTROEM"):
    return f"CARTESIAN COORDINATES ({unit})\n-------------------\nC {x} 0 0\nH 0 1 0\n\n".splitlines(True)


@pytest.mark.parametrize("geometry_index,expected", [(-1, 2.0), (0, 1.0), (1, 2.0)])
def test_orca_selects_angstrom_geometry_and_ignores_truncated_final_block(geometry_index, expected):
    lines = (
        coordinate_block(1.0) + coordinate_block(1.89, "A.U.")
        + coordinate_block(2.0) + coordinate_block(3.78, "A.U.")
        + "CARTESIAN COORDINATES (ANGSTROEM)\n----\nC 9 9 9\n".splitlines(True)
    )
    symbols, coords = QM_coords(lines, geometry_index, 2, "orca", "")
    assert symbols == ["C", "H"]
    assert coords == [[expected, 0.0, 0.0], [0.0, 1.0, 0.0]]


def test_orca_missing_geometry_is_empty():
    assert QM_coords(coordinate_block(2, "A.U."), -1, 2, "orca", "") == ([], [])


@pytest.mark.parametrize("filename", ["orca_TS_success.out", "orca_imag_freq.out"])
def test_real_orca_output_matches_cclib_geometry_charge_and_multiplicity(filename):
    source = Path(__file__).resolve().parents[1] / "Example_workflows" / "QCORR_processing_QM_outputs" / "QCORR_7" / filename
    obj = qprep.__new__(qprep)
    obj.args = SimpleNamespace(command_line=False, w_dir_main=str(source.parent))
    symbols, coords, charge, mult = obj._extract_qm_data(str(source))
    expected = ccread(str(source))
    assert symbols == [periodic_table()[number] for number in expected.atomnos]
    np.testing.assert_allclose(coords, expected.atomcoords[-1], atol=1e-6)
    assert (charge, mult) == (expected.charge, expected.mult)


@pytest.mark.parametrize("program,extension", [("gaussian", "com"), ("orca", "inp")])
def test_qprep_writes_input_from_orca_output(tmp_path, monkeypatch, program, extension):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "orca.out"
    source.write_text(
        "O   R   C   A\nNumber of atoms ... 2\nTotal Charge Charge .... -1\n"
        "Multiplicity Mult .... 2\n" + "".join(coordinate_block(2.0))
    )
    destination = tmp_path / "inputs"
    qprep(files=[str(source)], program=program, qm_input="HF STO-3G", destination=str(destination))
    output = destination / f"orca.{extension}"
    assert output.exists()
    text = output.read_text()
    assert ("* xyz -1 2" if program == "orca" else "\n-1 2\n") in text
    assert "2.00000000" in text
