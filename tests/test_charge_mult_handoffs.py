"""Electronic states must survive mapping, overrides and module handoffs."""

import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ase.calculators.singlepoint import SinglePointCalculator
from rdkit import Chem
from rdkit.Chem import AllChem

from aqme.argument_parser import set_options
from aqme.atom_indices import write_mapped_sdf
from aqme.charge import resolve_charge_mult, store_charge_mult, write_xyz_with_state
from aqme.cmin import cmin, _run_famex_worker
from aqme.csearch import csearch
from aqme.csearch.utils import resolve_racerts_charge
from aqme.qcorr import qcorr
from aqme.qdescp import PropertyCalculator, qdescp
from aqme.qprep import qprep
from aqme.utils import load_sdf, read_xyz_charge_mult

pytestmark = pytest.mark.fast
LOG = SimpleNamespace(write=lambda message: None, finalize=lambda: None)
OVERRIDES = [(None,None), (0,None), (None,1), (0,1), (-1,2)]


def mol(mapped=False, charge=2, mult=3):
    value = Chem.AddHs(Chem.MolFromSmiles('[CH3:7][CH2:19][OH:31]' if mapped else 'CCO'))
    assert AllChem.EmbedMolecule(value, randomSeed=7) == 0
    return store_charge_mult(value, charge, mult)


def sdf(path, values):
    with Chem.SDWriter(str(path)) as writer:
        for value in values:
            write_mapped_sdf(writer, value)
    return path


def expected(override):
    return tuple(value if value is not None else fallback for value, fallback in zip(override, (2,3)))


@pytest.mark.parametrize('mapped', [False,True])
@pytest.mark.parametrize('override', OVERRIDES)
@pytest.mark.parametrize('source_format', ['csv','sdf','xyz'])
def test_real_csearch_keeps_record_state_and_honors_each_override(tmp_path, monkeypatch, mapped, override, source_format):
    monkeypatch.chdir(tmp_path)
    value = mol(mapped)
    if source_format == 'csv':
        source = tmp_path / 'input.csv'
        pd.DataFrame({'code_name':['molecule'], 'SMILES':['[CH3:7][CH2:19][OH:31]' if mapped else 'CCO'],
                      'charge':[2], 'mult':[3]}).to_csv(source, index=False)
    elif source_format == 'sdf':
        source = sdf(tmp_path / 'input.sdf', [value])
    else:
        source = tmp_path / 'input.xyz'
        write_xyz_with_state(value, source)
    app = csearch(input=str(source), charge=override[0], mult=override[1], program='rdkit',
                  sample=1, auto_sample=False, auto_cluster=False, nprocs=1)
    assert app.success
    outputs = list((tmp_path / 'CSEARCH').glob('*.sdf'))
    assert outputs
    for output in outputs:
        for record in load_sdf(output):
            assert resolve_charge_mult(mol=record) == expected(override)


@pytest.mark.parametrize('smiles,state', [('[NH4+]',(1,1)), ('[NH4+:7]',(1,1)), ('[CH3]',(0,2)), ('[CH3:7]',(0,2))])
def test_smiles_formal_charge_and_radicals_are_inferred_before_sampling(tmp_path, monkeypatch, smiles, state):
    monkeypatch.chdir(tmp_path)
    app = csearch(smi=smiles, name='implicit', sample=1, auto_sample=False, auto_cluster=False, nprocs=1)
    assert app.success
    for record in load_sdf(tmp_path / 'CSEARCH/implicit_rdkit.sdf'):
        assert resolve_charge_mult(mol=record) == state


@pytest.mark.parametrize('mapped', [False,True])
def test_real_cli_explicit_zero_and_singlet_override_csv(tmp_path, mapped):
    source = tmp_path / 'input.csv'
    pd.DataFrame({'code_name':['molecule'], 'SMILES':['[CH3:7][OH:19]' if mapped else 'CO'],
                  'charge':[2], 'mult':[3]}).to_csv(source, index=False)
    result = subprocess.run([sys.executable,'-m','aqme','--csearch','--input',str(source),
                             '--charge','0','--mult','1','--sample','1','--auto_sample','False'],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    for record in load_sdf(tmp_path / 'CSEARCH/molecule_rdkit.sdf'):
        assert resolve_charge_mult(mol=record) == (0,1)


@pytest.mark.parametrize('comment,state', [('charge=2 mult=3',(2,3)), ('charge = -1 mult = 2',(-1,2)),
                                          ('2 3',(2,3)), ('neutral comment',(0,1))])
def test_xyz_state_is_read_from_its_own_frame(tmp_path, comment, state):
    path = tmp_path / 'frames.xyz'
    path.write_text(f'1\n{comment}\nH 0 0 0\n1\ncharge=7 mult=8\nH 0 0 0\n')
    assert read_xyz_charge_mult(path) == state


def test_racerts_charge_uses_the_selected_sdf_record_and_xyz_comment(tmp_path):
    first, second = mol(charge=0,mult=1), mol(charge=-1,mult=2)
    source = sdf(tmp_path / 'states.sdf', [first,second])
    args = SimpleNamespace(charge=None)
    assert resolve_racerts_charge(args, second, source, LOG) == -1
    path = tmp_path / 'ion.xyz'
    write_xyz_with_state(second, path)
    assert resolve_racerts_charge(args, second, path, LOG) == -1
    args.charge = 0
    assert resolve_racerts_charge(args, second, path, LOG) == 0


@pytest.mark.parametrize('mapped', [False,True])
@pytest.mark.parametrize('override', OVERRIDES)
@pytest.mark.parametrize('workers', [1,3])
def test_cmin_keeps_each_records_state_through_backend_filters_and_frequency(tmp_path, monkeypatch, mapped, override, workers):
    module = importlib.import_module('aqme.cmin')
    app = cmin.__new__(cmin)
    app.args = set_options({'program':'mace','nprocs':workers,'charge':override[0],'mult':override[1],
                            'freq':True, 'auto_cluster':False})
    app.args.log = LOG
    app.name, app.cmin_folder, app.success = 'states', tmp_path, True
    app.mols = [mol(mapped,0,1), mol(mapped,2,3)]
    app.sdwriter = Chem.SDWriter(str(tmp_path / 'states.sdf'))
    app.sdwriterall = Chem.SDWriter(str(tmp_path / 'all.sdf'))
    seen, filter_states, frequency_states = [], [], []

    class Explorer:
        def __init__(self, atoms, default_charge, default_spin, **kwargs):
            assert atoms.info == {'charge':default_charge, 'spin':default_spin}
            seen.append((default_charge,default_spin))
            self.atoms = atoms
            self.atoms.calc = SinglePointCalculator(atoms, energy=float(default_charge))

        def run(self, **kwargs):
            return {'optimized_atoms':self.atoms, 'converged':True}

    monkeypatch.setitem(sys.modules, 'famex', SimpleNamespace(Explorer=Explorer))
    app._log_famex_citation = lambda: None

    def filters(self, ids, energies, mols):
        states = {resolve_charge_mult(mol=mols[i]) for i in ids}
        assert len(states) == 1  # Do not compare energies across electronic states.
        filter_states.extend(states)
        return ids

    monkeypatch.setattr(module, 'conformer_filters', filters)
    app._calculate_frequencies = lambda value, name, charge, mult: frequency_states.append((charge,mult))
    app._write_frequencies_report = lambda results: None
    assert app.compute_cmin('unused.sdf')
    states = [tuple(user if user is not None else source for user,source in zip(override, state))
              for state in [(0,1),(2,3)]]
    assert sorted(seen) == sorted(states) == sorted(frequency_states)
    assert set(filter_states) == set(states)
    for path in [tmp_path / 'states.sdf', tmp_path / 'all.sdf']:
        assert sorted(resolve_charge_mult(mol=value) for value in load_sdf(path)) == sorted(states)


def test_cmin_clustering_keeps_a_conformer_for_each_electronic_state(tmp_path, monkeypatch):
    module = importlib.import_module('aqme.cmin')
    app = cmin.__new__(cmin)
    app.args = set_options({'program':'mace','nprocs':1,'auto_cluster':True,'sample':1})
    app.args.log = LOG
    app.name, app.cmin_folder, app.success = 'states',tmp_path,True
    app.mols = [mol(charge=q,mult=m) for q,m in [(0,1),(0,1),(2,3),(2,3)]]
    app.sdwriter = Chem.SDWriter(str(tmp_path/'states.sdf'))
    app.sdwriterall = Chem.SDWriter(str(tmp_path/'all.sdf'))
    app._log_famex_citation = lambda: None
    app._optimize_with_famex = lambda value,*args: (value,0.0,True)
    monkeypatch.setattr(module,'conformer_filters',lambda self,ids,*args: ids)
    seen = []
    def cluster(self,group,*args):
        states = {resolve_charge_mult(mol=value) for value in group}
        assert len(states) == 1
        seen.extend(states)
        return group[:1]
    monkeypatch.setattr(module,'cluster_conformers',cluster)
    assert app.compute_cmin('unused.sdf')
    assert sorted(seen) == [(0,1),(2,3)]
    assert sorted(resolve_charge_mult(mol=value) for value in load_sdf(tmp_path/'states.sdf')) == [(0,1),(2,3)]


@pytest.mark.parametrize('mapped', [False,True])
@pytest.mark.parametrize('override', OVERRIDES)
@pytest.mark.parametrize('program', ['gaussian','orca'])
def test_qprep_writes_inherited_and_overridden_state(tmp_path, mapped, override, program):
    app = qprep.__new__(qprep)
    app.args = set_options({'program':program,'charge':override[0],'mult':override[1], 'qm_input':'HF STO-3G'})
    app.args.w_dir_main, app.args.log = tmp_path, LOG
    types, positions, charge, mult, found = app.qprep_coords('input.sdf',mol(mapped),'sdf')
    assert found and (charge,mult) == expected(override)
    path = app.write({'atom_types':types,'cartesians':positions,'charge':charge,'mult':mult,'name':'state'})
    header = f'{charge} {mult}' if program == 'gaussian' else f'* xyz {charge} {mult}'
    assert header in (tmp_path / path).read_text().splitlines()


@pytest.mark.parametrize('program', ['gaussian','orca'])
@pytest.mark.parametrize('override', OVERRIDES)
def test_real_qprep_xyz_conversion_keeps_title_state(tmp_path, monkeypatch, program, override):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / 'input.xyz'
    write_xyz_with_state(mol(),source)
    original = source.read_bytes()
    qprep(files=str(source),program=program,qm_input='HF STO-3G',charge=override[0],mult=override[1],
          destination=str(tmp_path / 'QCALC'))
    suffix = 'com' if program == 'gaussian' else 'inp'
    charge,mult = expected(override)
    header = f'{charge} {mult}' if program == 'gaussian' else f'* xyz {charge} {mult}'
    assert header in next((tmp_path / 'QCALC').glob(f'*.{suffix}')).read_text().splitlines()
    assert source.read_bytes() == original


@pytest.mark.parametrize('override', OVERRIDES)
@pytest.mark.parametrize('program', ['gaussian','orca'])
def test_qcorr_restart_keeps_state_and_honors_explicit_override(monkeypatch, tmp_path, override, program):
    module = importlib.import_module('aqme.qcorr')
    app = qcorr.__new__(qcorr)
    app.args = set_options({'charge':override[0], 'mult':override[1]})
    app.args.w_dir_main = tmp_path
    seen = {}
    monkeypatch.setattr(module, 'qprep', lambda **kwargs: seen.update(kwargs))
    data = {'charge':2, 'mult':3, 'metadata':{'keywords line':'HF STO-3G','memory':'4GB','processors':1}}
    app._generate_qprep_input(tmp_path, data, 'state.log', ['H'], [[0,0,0]], program)
    assert (seen['charge'],seen['mult']) == expected(override)


@pytest.mark.parametrize('mapped', [False,True])
@pytest.mark.parametrize('override', OVERRIDES)
def test_qdescp_preserves_effective_state_in_xyz_descriptor_sdf_and_saved_cmin(tmp_path, monkeypatch, mapped, override):
    monkeypatch.chdir(tmp_path)
    source = sdf(tmp_path / 'input.sdf', [mol(mapped)])
    app = qdescp.__new__(qdescp)
    app.args = set_options({'charge':override[0],'mult':override[1], 'geom_opt':False,
                            'destination':str(tmp_path / 'QDESCP')})
    app.args.initial_dir, app.args.log = tmp_path, LOG
    app.property_calc = PropertyCalculator(app.args)
    xyzs, charges, mults = app._get_conformer_data(str(source), 'input','sdf')
    assert list(zip(charges,mults)) == [expected(override)]
    passing, files = app.property_calc.calculate_properties(xyzs[0],charges[0],mults[0],Path(xyzs[0]).stem,
                                                           tmp_path / 'QDESCP', source_sdf=str(source))
    assert passing
    assert read_xyz_charge_mult(files['xyz']) == expected(override)
    for key in ['sdf_descriptor','sdf_all','sdf_filtered']:
        assert resolve_charge_mult(mol=load_sdf(files[key])[0]) == expected(override)


def test_qdescp_uses_multiplicity_not_unpaired_electrons_at_famex_boundary(tmp_path, monkeypatch):
    source = sdf(tmp_path / 'input.sdf', [mol(charge=1,mult=2)])
    xyz = tmp_path / 'input_conf_1.xyz'
    write_xyz_with_state(load_sdf(source)[0], xyz)
    args = set_options({'geom_opt':True})
    args.log = LOG
    app = PropertyCalculator(args)
    monkeypatch.setattr(cmin, '_validate_program', lambda self: None)
    seen = []
    def optimize(self, value, name, charge, mult, constraints):
        seen.append((charge,mult))
        return value, 0.0, True
    monkeypatch.setattr(cmin, '_optimize_with_famex', optimize)
    assert app._run_cmin_minimization({'xyz':str(xyz), 'sdf_all':tmp_path/'all.sdf',
                                     'sdf_filtered':tmp_path/'filtered.sdf'}, 1,2,'input_conf_1',str(source))
    assert seen == [(1,2)]


@pytest.mark.parametrize('mult', [1,2,3])
def test_morfeus_receives_multiplicity_minus_one_only_at_xtb_boundary(tmp_path, monkeypatch, mult):
    module = importlib.import_module('aqme.qdescp_utils')
    xyz = tmp_path / 'input.xyz'
    write_xyz_with_state(mol(charge=0,mult=mult),xyz)
    args = set_options({})
    args.log = LOG
    seen = []

    class XTB:
        def __init__(self,*args,**kwargs):
            seen.append(kwargs['n_unpaired'])
            raise RuntimeError('Stop after validating the external backend inputs')

    monkeypatch.setattr(module,'XTB',XTB)
    monkeypatch.setattr(module,'morfeus_global_descps',lambda *args,**kwargs: args[3])
    monkeypatch.setattr(module,'morfeus_local_descps',lambda *args,**kwargs: args[3])
    module.calculate_morfeus_descriptors(str(xyz),SimpleNamespace(args=args),0,mult,[],'input')
    assert seen[:3] == [mult - 1] * 3
    # Singlet-triplet gap intentionally evaluates an additional triplet.
    assert seen[3:] == ([2] if mult == 1 else [])


@pytest.mark.parametrize('charge,mult', [(1.2,1),(0,0),(0,1.5),(float('nan'),1),(0,-1)])
def test_invalid_electronic_state_is_not_silently_rounded(charge,mult):
    with pytest.raises(ValueError):
        resolve_charge_mult(charge,mult)


def test_sdf_files_with_identical_smiles_but_different_states_are_not_duplicates(tmp_path):
    paths = []
    for index, state in enumerate([(0,1),(2,3)]):
        value = mol(charge=state[0],mult=state[1])
        value.SetProp('SMILES','CCO')
        paths.append(str(sdf(tmp_path / f'state{index}.sdf',[value])))
    app = qdescp.__new__(qdescp)
    app.args = set_options({'files':paths})
    app.args.log = LOG
    assert app.get_unique_files() == paths
    app.args.charge, app.args.mult = 0,1
    assert app.get_unique_files() == paths[:1]


def test_descriptor_csv_reports_effective_overrides_without_changing_input(tmp_path):
    source = tmp_path / 'input.csv'
    pd.DataFrame({'code_name':['molecule'],'SMILES':['CCO'],'charge':[2],'mult':[3]}).to_csv(source,index=False)
    original = source.read_bytes()
    app = qdescp.__new__(qdescp)
    app.args = set_options({'csv_name':str(source),'charge':0,'mult':1})
    app.args.log = LOG
    result = app._prepare_combined_dataframe(pd.DataFrame({'code_name':['molecule'],'HOMO':[-5.0]}))
    assert result['charge'].tolist() == [0] and result['mult'].tolist() == [1]
    assert source.read_bytes() == original


def test_json_state_metadata_does_not_duplicate_csv_charge_columns(tmp_path):
    folder = tmp_path / 'boltz'
    folder.mkdir()
    (folder / 'molecule_boltz.json').write_text(json.dumps({'charge':2,'mult':3,'HOMO':-5.0}))
    app = qdescp.__new__(qdescp)
    app.args = set_options({})
    data = app._process_boltz_json_files(tmp_path, ['molecule'])
    assert data.columns.tolist() == ['code_name','HOMO']


def test_different_electronic_states_are_not_boltzmann_averaged(tmp_path):
    files = []
    for index, state in enumerate([(0,1),(2,3)]):
        path = tmp_path / f'molecule_conf_{index + 1}.json'
        path.write_text(json.dumps({'total energy':-1.0, 'charge':state[0],'mult':state[1],
                                    'HOMO':-5.0,'prefixes_atom_prop':[]}))
        files.append(str(path))
    app = qdescp.__new__(qdescp)
    app.args, app.success = set_options({}), True
    messages = []
    app.args.log = SimpleNamespace(write=messages.append)
    app.get_boltz_props(files,'mixed',tmp_path,'xtb',{},[],None,[])
    assert not (tmp_path / 'mixed_boltz.json').exists()
    assert any('different charges/multiplicities' in message for message in messages)
