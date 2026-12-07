"""Final descriptor CSVs suppress float noise without truncating small values."""

import csv
from types import SimpleNamespace

import pandas as pd
import pytest

from aqme.argument_parser import set_options
from aqme.qdescp import qdescp


pytestmark = pytest.mark.fast
LEVELS = ("full", "denovo", "interpret")
VALUES = [15.894400000000001, -15.894400000000001, 1.23456789012345,
          1.23456789012345e-20, 1.23456789012345e20, 0.0, float("nan")]


def runner(tmp_path, name_db):
    app = qdescp.__new__(qdescp)
    app.args = set_options({"robert": name_db == "ROBERT"})
    app.args.initial_dir = tmp_path
    app.args.log = SimpleNamespace(write=lambda message: None)
    return app


def check_csv(path, column):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row[column] for row in rows[:2]] == ["15.8944", "-15.8944"]
    assert rows[-1][column] == ""
    # A relative tolerance with no absolute floor catches accidental loss of
    # tiny nonzero descriptors as well as truncation of meaningful digits.
    for row, expected in zip(rows[:-1], VALUES[:-1]):
        assert float(row[column]) == pytest.approx(expected, rel=5e-15, abs=0)
    return rows


@pytest.mark.parametrize("name_db", ["ROBERT", "Descriptors"])
@pytest.mark.parametrize("targets", [[], [1]], ids=["all-atoms", "selected-atom"])
def test_final_csv_precision_survives_postprocessing(tmp_path, name_db, targets):
    app = runner(tmp_path, name_db)
    app.args.qdescp_atoms = targets
    codes = [f"mol_{index}" for index in range(len(VALUES))]
    source = tmp_path / "input.csv"
    pd.DataFrame({"code_name": codes, "SMILES": ["CO"] * len(codes),
                  "target": list(range(len(codes)))}).to_csv(source, index=False)
    original_input = source.read_bytes()
    app.args.csv_name = str(source)
    data = pd.DataFrame({"code_name": codes, "HOMO": VALUES})
    original_data = data.copy(deep=True)
    destination = tmp_path / "QDESCP"
    destination.mkdir()
    app._generate_output_files(destination, data, name_db, tmp_path / "AQME_run.csv")

    for level in LEVELS:
        filename = f"AQME-{name_db}_{level}_input.csv"
        rows = check_csv(tmp_path / filename, "HOMO")
        assert [row["code_name"] for row in rows] == codes
        assert [int(row["target"]) for row in rows] == list(range(len(codes)))
        if not targets:
            check_csv(destination / "raw_data" / filename, "HOMO")
    assert source.read_bytes() == original_input
    pd.testing.assert_frame_equal(data, original_data)


@pytest.mark.parametrize("name_db", ["ROBERT", "Descriptors"])
def test_multi_smiles_final_csv_uses_the_same_precision(tmp_path, name_db):
    app = runner(tmp_path, name_db)
    codes = [f"mol_{index}" for index in range(len(VALUES))]
    source = tmp_path / "multi.csv"
    pd.DataFrame({"code_name": codes,
                  "SMILES_a": ["C" * (index + 1) + "O" for index in range(len(codes))],
                  "SMILES_b": ["C" * (index + 1) for index in range(len(codes))],
                  }).to_csv(source, index=False)
    groups = app._prepare_multi_smiles_groups(
        source, tmp_path / "QDESCP", [("SMILES_a", "a"), ("SMILES_b", "b")]
    )
    # Deliberately give the merge unformatted group files to verify its final
    # CSV write also removes floating-point artifacts after reading them back.
    for group in groups:
        for level in LEVELS:
            path = group["destination"] / f"AQME-{name_db}_{level}_multi_{group['suffix']}.csv"
            pd.DataFrame({"code_name": codes, "HOMO": VALUES}).to_csv(path, index=False)
    app._merge_multi_smiles_outputs(source, groups)
    for level in LEVELS:
        path = tmp_path / f"AQME-{name_db}_{level}_multi.csv"
        check_csv(path, "HOMO_a")
        check_csv(path, "HOMO_b")
