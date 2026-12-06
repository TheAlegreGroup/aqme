"""Each conformer workflow must honor its own energy window."""

from types import SimpleNamespace

import pytest
from rdkit import Chem

from aqme.argument_parser import set_options
from aqme.csearch import csearch
from aqme.filter import conformer_filters


def make_runner(search_window, min_window):
    runner = csearch.__new__(csearch)
    runner.args = set_options({"ewin_csearch": search_window, "ewin_cmin": min_window})
    runner.args.log = SimpleNamespace(write=lambda message: None)
    return runner


def conformers():
    mol = Chem.MolFromSmiles("CCC")
    conf = Chem.Conformer(3)
    for i, position in enumerate([(0, 0, 0), (1.5, 0, 0), (2, 1.4, 0)]):
        conf.SetAtomPosition(i, position)
    mol.AddConformer(conf)
    return [Chem.Mol(mol) for _ in range(3)]


@pytest.mark.parametrize("search_window,min_window,search_expected,min_expected", [
    (3.0, 10.0, [0, 1], [0, 1, 2]),
    (10.0, 3.0, [0, 1, 2], [0, 1]),
])
def test_csearch_and_cmin_use_independent_windows(
    search_window, min_window, search_expected, min_expected
):
    runner = make_runner(search_window, min_window)
    mols = conformers()
    energies = [0.0, 2.0, 7.0]
    assert runner._select_conformers(mols, energies, "test", "MMFF") == search_expected
    assert conformer_filters(runner, [0, 1, 2], energies, mols) == min_expected


def test_no_force_field_still_skips_filters_unless_requested():
    runner = make_runner(3.0, 10.0)
    mols = conformers()
    energies = [0.0, 2.0, 7.0]
    assert runner._select_conformers(mols, energies, "test", "NO FF") == [0, 1, 2]
    assert runner._select_conformers(mols, energies, "test", "NO FF", force_filters=True) == [0, 1]
