"""Chemical identity must survive every user/backend indexing boundary."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.argument_parser import set_options
from aqme.atom_indices import (
    align_conformer_atoms, atom_map_to_index, atomic_values, copy_atom_identity,
    integer_index, refresh_atom_map_metadata, write_mapped_sdf,
)
from aqme.cmin import cmin
from aqme.csearch.base import csearch
from aqme.csearch.crest import create_xcontrol, nci_ts_mol
from aqme.csearch.utils import (
    _translate_constraint_indices, label_haptic_ring_atoms, minimize_rdkit_energy,
    resolve_racerts_reacting_atoms, smi_to_mol, smiles_metadata_for_csearch,
    _dedup_key_from_mol_config,
)
from aqme.qdescp import PropertyCalculator, qdescp
from aqme.qdescp_utils import (
    apply_atom_map_to_mol, extract_smiles_from_file, get_matches_idx_n_prefix,
    validate_atom_mapping_consistency,
)
from aqme.qprep import qprep
from aqme.qcorr import qcorr
from aqme.qcorr_utils import check_isomerization

pytestmark = pytest.mark.fast
LOG = SimpleNamespace(write=lambda message: None, finalize=lambda: None)
SMILES = "[CH3:7][CH2:19][CH2:31][OH:43]"
H_SMILES = ("C(O[H:1])(C)", "[H:1]OCC", "CCO[H:1]", "C([H:1])(O)C", "C(O[2H:1])C")


def molecule(smiles=SMILES):
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles, params))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    return refresh_atom_map_metadata(mol)


def write_sdf(path, mols):
    with Chem.SDWriter(str(path)) as writer:
        for mol in mols:
            write_mapped_sdf(writer, mol)
    return str(path)


def optimizer(**kwargs):
    app = cmin.__new__(cmin)
    app.args = set_options(kwargs)
    app.args.log = LOG
    return app


@pytest.mark.parametrize("value", [-1, 0.1, 1.9, float('nan'), float('inf'), True, 'oops'])
def test_identifiers_are_never_truncated_or_wrapped(value):
    with pytest.raises(ValueError):
        integer_index(value)


@pytest.mark.parametrize('selected', [1,3,9])
def test_xyz_freeze_resolves_to_zero_based_atom_identity(selected):
    mol = molecule('C(O[H:1])C')
    actual = resolve_racerts_reacting_atoms(SimpleNamespace(freeze=[selected]), mol, 'mol.xyz', LOG)
    assert actual == [selected - 1]


@pytest.mark.parametrize("program", ["rdkit", "crest"])
@pytest.mark.parametrize("smiles", H_SMILES)
def test_numbered_hydrogen_survives_smiles_and_descriptor_assignment(tmp_path, program, smiles):
    metadata = smiles_metadata_for_csearch(smiles)
    mol, frozen, *_ = smi_to_mol(metadata['canonical_smiles'], program, LOG, 7,
                               [1], [], [], [], 1, original_smi=smiles)
    index = atom_map_to_index(mol)[1]
    atom = mol.GetAtomWithIdx(index)
    assert atom.GetSymbol() == 'H'
    assert mol.GetNumAtoms() == 9  # C2H6O, with no added or dropped hydrogen
    assert atom.GetNeighbors()[0].GetSymbol() == ('C' if '([H:1])' in smiles else 'O')
    assert frozen == [[index]]
    sdf = write_sdf(tmp_path / 'mapped_h.sdf', [mol])
    descriptor = qdescp.__new__(qdescp)
    descriptor.args = SimpleNamespace(log=LOG)
    values = list(range(100, 100 + mol.GetNumAtoms()))
    data = descriptor.assign_atomic_properties({'sentinel': values}, 'mapped_h',
                                               ['sentinel'], ['1'], structure_file=sdf)
    assert data['Atom_1_H_sentinel'] == values[index]
    assert f'1:{index}:H' in mol.GetProp('AQME_ATOM_MAP')


@pytest.mark.parametrize("smiles", H_SMILES[:3])
def test_real_csearch_keeps_numbered_hydrogen(tmp_path, monkeypatch, smiles):
    monkeypatch.chdir(tmp_path)
    app = csearch(smi=smiles, name='hydrogen', program='rdkit', sample=2,
                  auto_sample=False, auto_cluster=False, destination=str(tmp_path / 'CSEARCH'))
    assert app.success
    mols = list(Chem.SDMolSupplier(str(tmp_path / 'CSEARCH/hydrogen_rdkit.sdf'), removeHs=False))
    assert mols
    for mol in mols:
        index = atom_map_to_index(mol)[1]
        assert mol.GetNumAtoms() == 9
        assert mol.GetAtomWithIdx(index).GetSymbol() == 'H'
        assert mol.GetAtomWithIdx(index).GetNeighbors()[0].GetSymbol() == 'O'


@pytest.mark.parametrize("permutation", ['identity', 'reverse', 'roll'])
@pytest.mark.parametrize("backend", ['xtb', 'tblite', 'mace', 'aimnet2', 'orb', 'so3lr', 'uma'])
def test_all_constraints_follow_maps_for_every_cmin_backend(permutation, backend):
    mol = molecule()
    indices = list(range(mol.GetNumAtoms()))
    if permutation == 'reverse':
        indices.reverse()
    elif permutation == 'roll':
        indices = indices[3:] + indices[:3]
    mol = Chem.RenumberAtoms(mol, indices)
    mapping = atom_map_to_index(mol)
    runner = optimizer(program=backend, constraints_atoms=[7, 43], constraints_dist=[[7, 19, 1.5]],
                       constraints_angle=[[7, 19, 31, 110]], constraints_dihedral=[[7, 19, 31, 43, 60]])
    specs = runner._build_famex_constraints(mol)
    assert 'fix ' + ','.join(str(i) for i in sorted([mapping[7], mapping[43]])) in specs
    assert f'fixinternals_bond {mapping[7]},{mapping[19]} value=1.5' in specs
    assert f'fixinternals_angle {mapping[7]},{mapping[19]},{mapping[31]} value=110.0' in specs
    assert f'fixinternals_dihedral {mapping[7]},{mapping[19]},{mapping[31]},{mapping[43]} value=60.0' in specs


@pytest.mark.parametrize("nprocs", [1, 3])
def test_cmin_resolves_each_record_before_scheduling_workers(nprocs):
    first = molecule()
    second = Chem.RenumberAtoms(first, list(reversed(range(first.GetNumAtoms()))))
    app = optimizer(program='mace', nprocs=nprocs, constraints_atoms=[7])
    app.mols, app.name, app.success = [first, second], 'ensemble', True
    app._determine_charge_mult = lambda file: (0, 0)
    app._log_famex_citation = lambda: None
    app.sdwriterall = app.sdwriter = SimpleNamespace(close=lambda: None)
    seen = []

    def run(mol, name, charge, mult, constraints):
        index = int(constraints.split()[1])
        seen.append(mol.GetAtomWithIdx(index).GetAtomMapNum())
        return mol, None, False

    app._optimize_with_famex = run
    app.compute_cmin('unused.sdf')
    assert seen == [7, 7]


@pytest.mark.parametrize("backend", ["tblite", "mace"])
def test_optimizer_cannot_silently_swap_atoms_of_the_same_element(monkeypatch, backend):
    import sys
    from ase.calculators.singlepoint import SinglePointCalculator
    from aqme.cmin import _run_famex_worker

    mol = molecule('[CH3:7][CH3:19]')
    before = mol.GetConformer().GetPositions().copy()

    class Explorer:
        def __init__(self, atoms, **kwargs):
            self.atoms = atoms[[1,0] + list(range(2, len(atoms))) ]
            self.atoms.calc = SinglePointCalculator(self.atoms, energy=-1.0)

        def run(self, **kwargs):
            return {'converged':True, 'optimized_atoms':self.atoms}

    monkeypatch.setitem(sys.modules, 'famex', SimpleNamespace(Explorer=Explorer))
    monkeypatch.setattr('aqme.tblite_backend.optimize', lambda atoms, *args: Explorer(atoms).run())
    result, _, success, message = _run_famex_worker(mol, 'swapped', 0,1,None,backend,'min',0.05,2)
    assert not success and 'identity' in message
    np.testing.assert_array_equal(result.GetConformer().GetPositions(), before)


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_crest_writer_converts_all_constraint_types_exactly_once(tmp_path, monkeypatch, count):
    monkeypatch.setattr('aqme.csearch.crest.subprocess.run', lambda *args, **kwargs: None)
    values = [[], [], [], []]
    values[count - 1] = [[0]] if count == 1 else [list(range(count)) + [60.0]]
    output = tmp_path / 'constraints.inp'
    create_xcontrol(SimpleNamespace(crest_force=0.5), *values, 'unused.xyz', str(output))
    kind = ['atoms', 'distance', 'angle', 'dihedral'][count - 1]
    expected = ','.join(str(i) for i in range(1, count + 1))
    assert f'{kind}: {expected}' + ('' if count == 1 else ',60.0') in output.read_text()


def test_csearch_sdf_constraints_use_labels_before_sampling(tmp_path):
    mol = molecule()
    app = csearch.__new__(csearch)
    app.args = SimpleNamespace(freeze=[], program='rdkit', input='input.sdf', log=LOG)
    app._setup_output_directory = lambda: None
    app._should_use_racerts = lambda: False
    app._handle_3d_input = lambda name: None
    app._detect_metal_atoms = lambda *args: []
    seen = {}
    app.conformer_generation = lambda **kwargs: seen.update(kwargs)
    app.compute_confs((mol, 'mapped', 0, 1, [7], [[7,19,1.5]], [[7,19,31,110]],
                       [[7,19,31,43,60]], None, [], 1), SimpleNamespace(next=lambda: None), 1)
    assert seen['constraints_atoms'] == [[0]]
    assert seen['constraints_dist'] == [[0, 1, 1.5]]
    assert seen['constraints_angle'] == [[0, 1, 2, 110]]
    assert seen['constraints_dihedral'] == [[0, 1, 2, 3, 60]]


def test_crest_aggregate_keeps_h_labels_and_all_constraints():
    parts = ['[Cl-:43]', '[F:7][C:19]([H:31])([H:99])[H:105]']
    mol, frozen, distances, angles, dihedrals = nci_ts_mol(
        parts, LOG, 7, [105], [[7,19,1.8], [19,43,1.8]], [[7,19,43,180]], [[31,19,7,43,60]])
    mapping = atom_map_to_index(mol)
    assert set(mapping) == {7,19,31,43,99,105}
    assert frozen == [mapping[105]]
    assert distances == [[mapping[7],mapping[19],1.8], [mapping[19],mapping[43],1.8]]
    assert angles[0][:3] == [mapping[i] for i in [7,19,43]]
    assert dihedrals[0][:4] == [mapping[i] for i in [31,19,7,43]]
    assert mol.GetAtomWithIdx(mapping[99]).GetSymbol() == 'H'


def test_existing_symmetric_maps_are_never_reconstructed():
    mol = molecule('[CH3:7][CH3:19]')
    mol = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    before = atom_map_to_index(mol)
    apply_atom_map_to_mol(mol, '7:0:C;19:1:C', '[CH3:7][CH3:19]')
    assert atom_map_to_index(mol) == before


def test_stale_metadata_cannot_assign_carbon_label_to_oxygen():
    mol = Chem.MolFromSmiles('OC')
    with pytest.raises(ValueError, match='metadata'):
        apply_atom_map_to_mol(mol, '7:0:C')


def test_duplicate_labels_cannot_hide_behind_metadata(tmp_path):
    mol = Chem.MolFromSmiles('[CH3:1][OH:1]')
    mol.SetProp('AQME_ATOM_MAP', '1:0:C')
    source = str(tmp_path / 'duplicate.sdf')
    with Chem.SDWriter(source) as writer:
        writer.write(mol)  # Deliberately malformed external input.
    assert not validate_atom_mapping_consistency([source], {1}, extract_smiles_from_file, LOG)
    with pytest.raises(ValueError, match='multiple times'):
        optimizer(constraints_atoms=[1])._build_famex_constraints(mol)


@pytest.mark.parametrize('bad', [0.1, float('nan'), float('inf'), -1])
@pytest.mark.parametrize('count', [2,3,4])
def test_invalid_geometric_indices_fail_before_backend(bad, count):
    constraints = [[bad] + list(range(1, count)) + [60.0]]
    with pytest.raises(ValueError):
        optimizer()._add_fixinternals_specs([], constraints, count, 'bond', 'constraints_dist', 10)


@pytest.mark.parametrize('smiles', H_SMILES[:3])
def test_qdescp_alias_preserves_hydrogen_identity(tmp_path, smiles):
    source = write_sdf(tmp_path / 'source.sdf', [molecule('C(O[H:1])(C)')])
    alias = tmp_path / 'alias.sdf'
    qdescp.__new__(qdescp)._write_qdescp_alias_sdf(source, alias, smiles_metadata_for_csearch(smiles))
    mol = Chem.SDMolSupplier(str(alias), removeHs=False)[0]
    atom = mol.GetAtomWithIdx(atom_map_to_index(mol)[1])
    assert atom.GetSymbol() == 'H' and atom.GetNeighbors()[0].GetSymbol() == 'O'


def test_identical_csv_alias_keeps_a_specific_methylene_hydrogen(tmp_path):
    smiles = 'C([H:1])(O)C'
    mol = molecule(smiles)
    mol.SetProp('SMILES_INPUT', smiles)
    source = write_sdf(tmp_path / 'source.sdf', [mol])
    alias = tmp_path / 'alias.sdf'
    original_index = atom_map_to_index(mol)[1]
    qdescp.__new__(qdescp)._write_qdescp_alias_sdf(source, alias, smiles_metadata_for_csearch(smiles))
    actual = Chem.SDMolSupplier(str(alias), removeHs=False)[0]
    assert atom_map_to_index(actual)[1] == original_index
    np.testing.assert_allclose(actual.GetConformer().GetAtomPosition(original_index),
                               mol.GetConformer().GetAtomPosition(original_index), atol=5e-5)


def test_different_numbered_h_representations_do_not_guess_a_shared_identity():
    first = ('CCO', 'first', 0,1,[],[],[],[],None,[],1,'C([H:1])(O)C')
    second = first[:1] + ('second',) + first[2:11] + ('[H:1]C(O)C',)
    assert _dedup_key_from_mol_config(first) != _dedup_key_from_mol_config(second)


@pytest.mark.parametrize('records', [1,3])
def test_qdescp_one_based_conformer_names_keep_bonds_maps_and_properties(tmp_path, records):
    mols = []
    for index in range(records):
        mol = molecule('C(O[H:1])(C)')
        mol.SetProp('record', str(index + 1))
        mols.append(mol)
    source = write_sdf(tmp_path / 'source.sdf', mols)
    calc = PropertyCalculator(SimpleNamespace(geom_opt=False))
    for index, mol in enumerate(mols, start=1):
        xyz = tmp_path / f'molecule_conf_{index}.xyz'
        Chem.MolToXYZFile(mol, str(xyz))
        actual = calc._build_rdkit_mol_for_conf(str(xyz), source, xyz.stem)
        assert actual.GetProp('record') == str(index)
        assert actual.GetNumBonds() == mol.GetNumBonds()
        assert atom_map_to_index(actual) == atom_map_to_index(mol)


def test_qdescp_reordered_ensemble_has_one_common_atomic_array_order(tmp_path):
    first = molecule('C(O[H:1])(C)')
    second = Chem.RenumberAtoms(first, list(reversed(range(first.GetNumAtoms()))))
    source = write_sdf(tmp_path / 'ensemble.sdf', [first,second])
    first = Chem.SDMolSupplier(source, removeHs=False)[0]
    obj = qdescp.__new__(qdescp)
    obj.args = set_options({})
    obj.property_calc = PropertyCalculator(obj.args)
    xyzs, _, _ = obj._get_conformer_data(source, 'ensemble', 'sdf')
    for path in xyzs:
        actual = obj.property_calc._build_rdkit_mol_for_conf(path, source, Path(path).stem)
        np.testing.assert_allclose(actual.GetConformer().GetPositions(), first.GetConformer().GetPositions(), atol=1e-5)
        assert atom_map_to_index(actual)[1] == atom_map_to_index(first)[1]


def test_conformer_alignment_preserves_charge_multiplicity_energy_and_name(tmp_path):
    mol = molecule('C(O[H:1])C')
    for key, value in {'Real charge':'2', 'Mult':'3', 'Energy':'-12.345', '_Name':'charged_triplet'}.items():
        mol.SetProp(key, value)
    actual = align_conformer_atoms(mol, mol)
    for key in ['Real charge','Mult','Energy','_Name']:
        assert actual.GetProp(key) == mol.GetProp(key)
    source = write_sdf(tmp_path / 'triplet.sdf', [mol])
    obj = qdescp.__new__(qdescp)
    obj.args = set_options({})
    _, charges, multiplicities = obj._get_conformer_data(source, 'triplet', 'sdf')
    assert charges == [2] and multiplicities == [3]


@pytest.mark.parametrize("metadata_key", ["SMILES_INPUT", "_AQME_ORIGINAL_SMILES"])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("reordered", [False, True])
def test_unspecified_input_stereo_allows_both_realized_enantiomers(metadata_key, mapped, reordered):
    reference = molecule("C[C@H](O)N")
    opposite = molecule("C[C@@H](O)N")
    original = Chem.MolFromSmiles("CC(O)N")
    if mapped:
        for mol in (reference, opposite, original):
            for index in range(4):
                mol.GetAtomWithIdx(index).SetAtomMapNum(7 + 12 * index)
    reference.SetProp(metadata_key, Chem.MolToSmiles(original))
    before = Chem.MolToSmiles(reference)
    if reordered:
        opposite = Chem.RenumberAtoms(opposite, list(reversed(range(opposite.GetNumAtoms()))))
    expected_positions = {
        label: np.array(opposite.GetConformer().GetAtomPosition(index))
        for label, index in atom_map_to_index(opposite).items()
    }
    opposite.SetProp("Real charge", "0")
    opposite.SetProp("Mult", "1")
    aligned = align_conformer_atoms(reference, opposite)
    assert Chem.MolToSmiles(aligned) == Chem.MolToSmiles(opposite)
    assert atom_map_to_index(aligned) == atom_map_to_index(reference)
    for label, index in atom_map_to_index(aligned).items():
        np.testing.assert_array_equal(aligned.GetConformer().GetAtomPosition(index), expected_positions[label])
    assert aligned.GetProp("Real charge") == "0" and aligned.GetProp("Mult") == "1"
    assert Chem.MolToSmiles(reference) == before


@pytest.mark.parametrize("original", [None, "C[C@H](O)N", "CCCN"])
def test_declared_sdf_stereo_and_unrelated_metadata_stay_strict(original):
    reference = molecule("C[C@H](O)N")
    opposite = molecule("C[C@@H](O)N")
    if original is not None:
        reference.SetProp("SMILES_INPUT", original)
    with pytest.raises(ValueError, match="stereochemistry"):
        align_conformer_atoms(reference, opposite)


def test_partial_input_stereo_only_relaxes_unspecified_centers():
    reference = molecule("C[C@H](O)[C@H](N)C")
    reference.SetProp("SMILES_INPUT", "C[C@H](O)C(N)C")
    unspecified_flip = molecule("C[C@H](O)[C@@H](N)C")
    aligned = align_conformer_atoms(reference, unspecified_flip)
    assert Chem.MolToSmiles(aligned) == Chem.MolToSmiles(unspecified_flip)
    with pytest.raises(ValueError, match="stereochemistry"):
        align_conformer_atoms(reference, molecule("C[C@@H](O)[C@H](N)C"))


@pytest.mark.parametrize("original", ["CC=CC", "C/C=C/C"])
def test_input_double_bond_stereo_is_preserved_when_declared(original):
    reference = molecule("C/C=C/C")
    reference.SetProp("SMILES_INPUT", original)
    opposite = molecule("C/C=C\\C")
    if original == "CC=CC":
        aligned = align_conformer_atoms(reference, opposite)
        assert Chem.MolToSmiles(aligned) == Chem.MolToSmiles(opposite)
    else:
        with pytest.raises(ValueError, match="stereochemistry"):
            align_conformer_atoms(reference, opposite)


def test_unspecified_input_stereo_does_not_relax_connectivity_or_isotopes():
    reference = molecule("C[C@H](O)N")
    reference.SetProp("SMILES_INPUT", "CC(O)N")
    for other in ("C(O)CN", "[13CH3][C@@H](O)N"):
        with pytest.raises(ValueError, match="connectivity/stereochemistry"):
            align_conformer_atoms(reference, molecule(other))
    labeled = molecule("[13CH3][C@H](O)N")
    labeled.SetProp("SMILES_INPUT", "CC(O)N")
    with pytest.raises(ValueError, match="connectivity/stereochemistry"):
        align_conformer_atoms(labeled, reference)


def test_xyz_row_mismatch_is_rejected_instead_of_relabeling_coordinates(tmp_path):
    mol = molecule('C(O[H:1])(C)')
    source = write_sdf(tmp_path / 'mol.sdf', [mol])
    xyz = tmp_path / 'mol_conf_1.xyz'
    Chem.MolToXYZFile(mol, str(xyz))
    lines = xyz.read_text().splitlines()
    lines[2], lines[3] = lines[3], lines[2]
    xyz.write_text('\n'.join(lines))
    with pytest.raises(ValueError, match='mismatch'):
        PropertyCalculator(SimpleNamespace())._build_rdkit_mol_for_conf(str(xyz), source, xyz.stem)


def test_haptic_bookkeeping_does_not_replace_user_maps(tmp_path):
    mol = molecule('[CH2:7]1CCCC1')
    label_haptic_ring_atoms(mol, [{'ring_atoms': [0,1,2,3,4]}])
    assert mol.GetAtomWithIdx(0).GetAtomMapNum() == 7
    reread = Chem.SDMolSupplier(write_sdf(tmp_path / 'ring.sdf', [mol]), removeHs=False)[0]
    assert reread.HasProp('AQME_HAPTIC_GROUPS')
    assert atom_map_to_index(reread)[7] == 0


def test_morfeus_dictionary_order_cannot_shift_atomic_descriptors():
    assert atomic_values({3:303, 1:101, 2:202}, 3) == [101,202,303]
    with pytest.raises(ValueError, match='indices'):
        atomic_values({1:101, 3:303}, 3)


@pytest.mark.parametrize('label', [999, 1000, 1001, 15007])
def test_sdf_serialization_does_not_truncate_large_user_labels(tmp_path, label):
    mol = molecule(f'C(O[H:{label}])C')
    path = write_sdf(tmp_path / 'large_label.sdf', [mol])
    actual = Chem.SDMolSupplier(path, removeHs=False)[0]
    assert set(atom_map_to_index(actual)) == {label}
    assert actual.GetAtomWithIdx(atom_map_to_index(actual)[label]).GetSymbol() == 'H'
    assert ('V3000' in Path(path).read_text()) == (label > 999)


@pytest.mark.parametrize('smiles', ['C(O[H:1])C', '[CH3:1][CH3:2]', 'C([H:1])([H:2])O'])
def test_mapped_atoms_survive_permutation_and_xyz_identity_transfer(smiles):
    source = molecule(smiles)
    order = list(reversed(range(source.GetNumAtoms())))
    reordered = Chem.RenumberAtoms(source, order)
    aligned = align_conformer_atoms(source, reordered)
    assert atom_map_to_index(aligned) == atom_map_to_index(source)
    for label, index in atom_map_to_index(source).items():
        np.testing.assert_array_equal(aligned.GetConformer().GetAtomPosition(index),
                                      source.GetConformer().GetAtomPosition(index))
    target = Chem.MolFromXYZBlock(Chem.MolToXYZBlock(source))
    copy_atom_identity(source, target)
    assert atom_map_to_index(target) == atom_map_to_index(source)


@pytest.mark.parametrize('smiles', [
    'Cl[Pd](Cl)([P+](C)(C)C)[N+](C)(C)C', 'CC(C)(C)C',
])
def test_symmetric_conformer_alignment_stops_after_a_valid_match(monkeypatch, smiles):
    reference = Chem.AddHs(Chem.MolFromSmiles(smiles))
    reference.SetProp('SMILES_INPUT', smiles)
    reordered = Chem.RenumberAtoms(reference, list(reversed(range(reference.GetNumAtoms()))))
    get_isotope = Chem.Atom.GetIsotope
    checks = 0

    def counted_isotope(atom):
        nonlocal checks
        checks += 1
        # Count actual atom-identity checks rather than relying on a wall-clock
        # cutoff. Searching equivalent matches used to take minutes for Pd.
        assert checks <= 8 * reference.GetNumAtoms(), 'Alignment kept searching after a valid match'
        return get_isotope(atom)

    monkeypatch.setattr(Chem.Atom, 'GetIsotope', counted_isotope)
    aligned = align_conformer_atoms(reference, reordered)
    assert 0 < checks <= 8 * reference.GetNumAtoms()
    assert Chem.MolToSmiles(aligned) == Chem.MolToSmiles(reference)


def test_racerts_freeze_survives_aqme_post_minimization(tmp_path, monkeypatch):
    import sys
    mol = molecule('C(O[H:1])C')
    source = write_sdf(tmp_path / 'input.sdf', [mol])
    frozen_index = atom_map_to_index(mol)[1]
    before = np.array(mol.GetConformer().GetAtomPosition(frozen_index))
    seen = {}

    class Generator:
        def generate_conformers(self, **kwargs):
            seen.update(kwargs)
            return Chem.Mol(mol)

    monkeypatch.setitem(sys.modules, 'racerts', SimpleNamespace(ConformerGenerator=Generator))
    app = csearch.__new__(csearch)
    app.args = set_options({'freeze':[1], 'ff':'MMFF', 'program':'rdkit', 'charge':0, 'mult':1})
    app.args.log = LOG
    app.current_input_file = source
    app.csearch_folder = tmp_path

    def minimize(*args, **kwargs):
        result = args[0]
        minimize_rdkit_energy(result, 0, LOG, 'MMFF', 200, kwargs['constraints_atoms'], [], [], [])
        np.testing.assert_array_equal(result.GetConformer().GetAtomPosition(frozen_index), before)
        return 1, [result]

    app.min_after_embed = minimize
    app._run_racerts_sampling(mol, 'frozen', 0, 1, mol, [], 1, [], [], [], [])
    assert seen['reacting_atoms'] == seen['frozen_atoms'] == [frozen_index]


def test_qdescp_checks_maps_in_every_record_not_only_the_first(tmp_path):
    first = molecule('C(O[H:1])C')
    second = Chem.Mol(first)
    second.GetAtomWithIdx(atom_map_to_index(second)[1]).SetAtomMapNum(0)
    second.ClearProp('AQME_ATOM_MAP')
    # A stale file-level map must not conceal a record which lost its identity.
    source = tmp_path / 'missing.sdf'
    with Chem.SDWriter(str(source)) as writer:
        writer.write(first)
        writer.write(second)
    assert not validate_atom_mapping_consistency([str(source)], {1}, extract_smiles_from_file, LOG)


def test_same_element_smarts_roles_are_independent_of_smiles_order(tmp_path):
    roles = []
    for index, smiles in enumerate(['CCO', 'OCC']):
        mol = molecule(smiles)
        path = write_sdf(tmp_path / f'role{index}.sdf', [mol])
        match = get_matches_idx_n_prefix(SimpleNamespace(args=SimpleNamespace(log=LOG)), ['CC'], 'role', path)['CC']
        roles.append([sum(a.GetAtomicNum() > 1 for a in mol.GetAtomWithIdx(i).GetNeighbors())
                      for i in match['sorted_indices']])
    assert roles == [[1,2], [1,2]]


@pytest.mark.parametrize('program', ['gaussian','orca'])
def test_qprep_preserves_coordinate_rows_and_native_constraint_text(program):
    mol = molecule('C(O[H:1])(C)')
    obj = qprep.__new__(qprep)
    tail = 'B 1 2 F' if program == 'gaussian' else '%geom Constraints { B 0 1 C } end end'
    obj.args = set_options({'program':program, 'qm_end':tail})
    elements, coords, _, _ = obj._extract_mol_data(mol)
    lines = obj._format_coordinates({'atom_types':elements, 'cartesians':coords}).splitlines()
    index = atom_map_to_index(mol)[1]
    assert lines[index].split()[0] == 'H'
    assert obj.get_tail({'atom_types':elements}) == tail


def test_orca_constraint_block_is_written_after_geometry_terminator(tmp_path):
    obj = qprep.__new__(qprep)
    obj.args = set_options({'program':'orca', 'qm_input':'HF STO-3G',
                            'qm_end':'%geom Constraints { B 0 1 C } end end', 'nprocs':1})
    obj.args.w_dir_main = tmp_path
    name = obj.write({'atom_types':['O','H'], 'cartesians':[[0,0,0],[1,0,0]],
                      'charge':0, 'mult':2, 'name':'constraint'})
    assert '\n*\n%geom Constraints' in (tmp_path / name).read_text()


def test_qcorr_reordering_is_not_isomerization_but_changed_connectivity_is():
    mol = molecule('CO')
    coords = mol.GetConformer().GetPositions()
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    order = list(reversed(range(len(elements))))
    data = {'Initial csv':pd.DataFrame(), 'Atoms input':elements, 'Coords input':coords,
            'Atoms output':[elements[i] for i in order], 'Coords output':coords[order].copy(),
            'VdW radii fraction':0.5, 'Covalent radii fraction':1.1}
    assert not check_isomerization(data, 'mol_1.log')
    data['Coords output'][0] += 100
    assert check_isomerization(data, 'mol_1.log')


def test_qcorr_displacement_keeps_atom_and_mode_indices_paired():
    obj = qcorr.__new__(qcorr)
    obj.args = set_options({'amplitude_ifreq':0.2})
    data = {'natom':3, 'vibfreqs':[-100], 'vibdisps':[[[1,0,0],[0,2,0],[0,0,3]]],
            'metadata':{'ground or transition state':'ground_state'}}
    actual = obj.fix_imag_freqs(data, [[0.,0.,0.] for _ in range(3)])
    np.testing.assert_allclose(actual, [[0.2,0,0],[0,0.4,0],[0,0,0.6]])
