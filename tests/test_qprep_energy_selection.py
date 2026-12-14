"""Energy selection must use the true minimum even in unsorted SDF files."""

import pytest
from rdkit import Chem

from aqme.qprep import qprep
from aqme.utils import _filter_mols_by_criteria


def mols():
    result = []
    for index, energy in enumerate([8.0, -2.0, 0.0, -2.0]):
        mol = Chem.MolFromSmiles("C")
        mol.SetIntProp("record", index)
        mol.SetProp("Energy", str(energy))
        conf = Chem.Conformer(1)
        conf.SetAtomPosition(0, (index + 1.0, 0, 0))
        mol.AddConformer(conf)
        result.append(mol)
    return result


@pytest.mark.parametrize("criterion,expected", [("lowest_only", [1]), (2, [1, 3]), (99, [1, 3, 2, 0]), (3.0, [1, 3, 2])])
def test_unsorted_records_are_selected_by_energy_with_stable_ties(criterion, expected):
    original = mols()
    selected = _filter_mols_by_criteria(original, criterion)
    assert [mol.GetIntProp("record") for mol in selected] == expected
    assert [mol.GetIntProp("record") for mol in original] == [0, 1, 2, 3]


@pytest.mark.parametrize("energy", [None, "bad", "nan", "inf"])
def test_missing_or_invalid_energy_is_not_treated_as_lowest(energy):
    original = mols()
    if energy is None:
        original[0].ClearProp("Energy")
    else:
        original[0].SetProp("Energy", energy)
    with pytest.raises(ValueError, match="finite Energy"):
        _filter_mols_by_criteria(original, "lowest_only")


@pytest.mark.parametrize("criterion", [0, -1, 0.0, -1.0, float("nan")])
def test_invalid_selection_limits_are_rejected(criterion):
    with pytest.raises(ValueError):
        _filter_mols_by_criteria(mols(), criterion)


def test_empty_selection_and_no_filter_preserve_existing_contract():
    assert _filter_mols_by_criteria([], "lowest_only") == []
    original = [None, *mols()]
    assert _filter_mols_by_criteria(original, None) is original


def test_qprep_writes_true_lowest_energy_geometry_from_unsorted_sdf(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "unsorted.sdf"
    with Chem.SDWriter(str(source)) as writer:
        for mol in mols():
            writer.write(mol)
    original = source.read_bytes()
    destination = tmp_path / "inputs"
    qprep(files=[str(source)], program="gaussian", qm_input="HF STO-3G", lowest_only=True, destination=str(destination))
    files = list(destination.glob("*.com"))
    assert len(files) == 1
    assert "2.00000000" in files[0].read_text()
    assert source.read_bytes() == original
