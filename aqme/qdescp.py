r"""
Parameters
----------

General
+++++++

   w_dir_main : str, default=os.getcwd()
      Working directory
   destination : str, default=None,
      Directory to create the JSON file(s)
   program : str, default='xtb'
      Workflow used to create descriptors. If omitted, QDESCP uses 'xtb'.
      Current options: 'xtb', 'nmr'. Specify 'nmr' for the NMR workflow.
   nprocs : int, default=None
      Number of xTB jobs run in parallel with 1 proc each (1 proc for reproducibility 
      in the results). Also, nprocs used in CSEARCH
   qdescp_atoms : list of str, default=[]
      Type of atom or group to calculate atomic properties. This option admits atoms 
      (i.e., qdescp_atoms=['P']) and SMART patterns (i.e., qdescp_atoms=['C=O']).
      Numbers select atom-map labels when present, or one-based atom positions
      for XYZ and entirely unmapped SDF inputs. SMILES inputs require atom-map labels.
   robert : bool, default=True
      Creates a database ready to use in an AQME-ROBERT machine learning workflow,
      combining the input CSV with SMILES/code_name and the calculated xTB/MORFEUS descriptors

xTB and MORFEUS descriptors
+++++++++++++++++++++++++++

   files or input (both options are valid) : list of str, default=''
      Filenames of SDF/PDB/XYZ/CSV files to calculate xTB descriptors. If CSV is selected, a CSV
      with two columns is required (code_name and SMILES), since AQME will generate conformers
      from SMILES with CSEARCH before QDESCP generates descriptors.
   charge : int, default=None
      Charge of the calculations used in the following input files (charges from
      SDF files generated in CSEARCH are read automatically).
   mult : int, default=None
      Multiplicity of the calculations used in the following input files 
      (multiplicities from SDF files generated in CSEARCH are read automatically).
   qdescp_solvent : str, default=None
      Solvent used in the xTB property calculations (ALPB model). Not supported in
      this version of AQME: descriptors are calculated with PTB, which has no
      implicit solvation model, so setting it (or passing xTB solvation keywords
      such as --alpb or --gbsa) stops the run.
   boltz : bool, default=True
      Calculation of Boltzmann averaged xTB properties and addition of RDKit 
      molecular descriptors
   geom_opt : bool, default=True
      Performs an initial xTB geometry optimization before calculating descriptors
   vbur_radius : float or str, default='auto'
      Radius for the buried volume calculations of MORFEUS. 'auto' uses the
      MORFEUS default; a numeric value sets the radius explicitly.

NMR simulation
++++++++++++++

   files : list of str, default=''
      Filenames of conformer JSON files containing Gaussian NMR data
      (\*_conf_*.json can select the conformers in the working directory).
      Gaussian LOG files are not accepted directly by the NMR workflow.
   boltz : bool, default=True
      Calculation of Boltzmann averaged NMR shifts
   nmr_atoms : list of int, default=[6, 1]
      List containing the atom types (as atomic numbers) to consider. For 
      example, if the user wants to retrieve NMR shifts from C and H atoms 
      nmr_atoms=[6, 1]
   nmr_slope : list of float, default=[-1.0537, -1.0784]
      List containing the slope to apply for the raw NMR shifts calculated with 
      Gaussian. A slope needs to be provided for each atom type in the analysis 
      (i.e., for C and H atoms, the nmr_slope=[-1.0537, -1.0784]). These values 
      can be adjusted using the CHESHIRE repository.
   nmr_intercept : list of float, default=[181.7815, 31.8723]
      List containing the intercept to apply for the raw NMR shifts calculated 
      with Gaussian. An intercept needs to be provided for each atom type in the
      analysis (i.e., for C and H atoms, the nmr_intercept=[181.7815, 31.8723]).
      These values can be adjusted using the CHESHIRE repository.
   nmr_experim : str, default=None
      Filename of a CSV containing the experimental NMR shifts. Two columns are
      needed: A) 'atom_idx' should contain the indexes of the atoms to study as 
      seen in GaussView or other molecular visualizers (i.e., the first atom of 
      the coordinates has index 1); B) 'experimental_ppm' should contain the 
      experimental NMR shifts in ppm observed for the atoms.
"""
######################################################.
#        This file stores the QDESCP class           #
######################################################.

import os
import subprocess
import glob
import sys
import time
import json
import re
import shutil
import copy
import tempfile
import concurrent.futures as futures
import numpy as np
from progress.bar import IncrementalBar
import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem.PropertyMol import PropertyMol
from aqme.utils import (
    load_variables,
    read_xyz_charge_mult,
    mol_from_sdf_or_mol_or_mol2,
    check_files,
    check_dependencies,
    set_destination,
    load_sdf,
    nested_call,
    get_files,
    get_smiles_columns,
    read_csv_header,
    validate_input_stems,
    run_with_log_buffer,
    emit_task_log,
)
from aqme.qdescp_utils import (
    assign_prefix_atom_props,
    get_rdkit_properties,
    convert_ndarrays,
    read_json,
    calculate_morfeus_descriptors,
    collect_descp_lists,
    get_boltz_props_nmr,
    get_boltz,
    fix_cols_names,
    check_duplicate_smiles_columns,
    dict_to_json,
    full_level_boltz,
    get_mols_qdescp,
    get_matches_idx_n_prefix,
    auto_pattern,
    remove_invalid_smarts,
    update_atom_props_json,
    find_level_names,
    extract_conf_index,
    read_xyz_geometry,
    setup_env,
    get_sdf_property,
    extract_smiles_from_file,
    extract_numeric_mapping,
    validate_atom_mapping_consistency,
    apply_atom_map_to_mol,
)
from aqme.cmin import cmin as CMIN, cmin_output_name
from aqme.charge import (
    resolve_charge_mult, store_charge_mult, write_xyz_with_state, annotate_xyz_state, xyz_frame_states,
)
from aqme.atom_indices import (
    align_conformer_atoms, refresh_atom_map_metadata, validate_geometry_order, write_mapped_sdf,
)
from aqme.csearch import csearch as CSEARCH

from aqme.csearch.crest import xyzall_2_xyz
from aqme.csearch.utils import (
    _dedup_key_from_mol_config,
    generate_mol_from_csv,
    smiles_metadata_for_csearch,
)


# xTB flags that request an implicit solvation model, which QDESCP cannot use
# because its descriptors are calculated with PTB (no solvation available)
SOLVENT_KEYWORDS = ("--alpb", "--gbsa", "-g", "--cosmo", "--tmcosmo", "--cpcmx")

# Keep 15 significant digits in CSVs to suppress binary floating-point tails
# without rounding small descriptors to zero. Calculations and JSON stay intact.
QDESCP_CSV_FLOAT_FORMAT = "%.15g"

# per-row CSEARCH settings of a CSV that are copied to the CSV of each
# SMILES_<name> column when QDESCP runs a CSV with several SMILES columns
MULTI_SMILES_SETTINGS_COLS = (
    "charge", "mult", "constraints_atoms", "constraints_dist",
    "constraints_angle", "constraints_dihedral", "complex_type", "geom", "sample",
)


def normalize_qdescp_runtime_options(args):
    """Normalize and validate the QDESCP workflow options."""
    program = getattr(args, "program", None) or "xtb"
    program = str(program).lower()
    if program not in {"xtb", "nmr"}:
        raise ValueError(
            f"Program {program} not supported for QDESCP. Use 'xtb' or 'nmr'"
        )

    args.program = program
    return args


class PropertyCalculator:
    """Handles quantum chemical property calculations.
    
    This class manages the execution of quantum chemistry calculations and property
    collection using xTB and other tools. It handles:
    - XYZ file preparation
    - Charge and multiplicity assignment
    - Property calculation execution
    - Results collection and processing
    
    Attributes:
        args: AQME arguments object with calculation settings
    """
    
    def __init__(self, args):
        """Initialize property calculator.
        
        Args:
            args: AQME arguments object containing calculation parameters
        """
        self.args = args
        self._initialized_cmin_outputs = set()
        self._templates_by_name = {}
        
    def calculate_properties(self, xyz_file, charge, mult, name, destination, source_sdf=None):
        """Run property calculations for a molecule.
        
        Executes full quantum chemistry workflow:
        1. Prepares input files
        2. Runs xTB calculation
        3. Collects properties
        4. Processes results
        
        Args:
            xyz_file (str): Path to XYZ geometry file
            charge (int): Molecular charge
            mult (int): Molecular multiplicity 
            name (str): Base name for output files
            destination (Path): Output directory
            
        Returns:
            tuple: (success status, file paths dict)
        """
        # Prepare working directory
        dat_dir = destination / name
        dat_dir.mkdir(exist_ok=True, parents=True)
        
        # Set up file paths
        files = {
            'xyz': dat_dir / f"{name}.xyz",
            'json': dat_dir / f"{name}.json"
        }
        # A separate structure per conformer is authoritative for descriptor
        # matching, including geom_opt=False and reordered input ensembles.
        template = self._build_rdkit_mol_for_conf(str(xyz_file), source_sdf, name)
        if template is None:
            return False, {k: str(v) for k, v in files.items()}
        store_charge_mult(template, charge, mult)
        files['sdf_descriptor'] = dat_dir / f"{name}.sdf"
        with Chem.SDWriter(str(files['sdf_descriptor'])) as writer:
            write_mapped_sdf(writer, template)
        shutil.move(xyz_file, str(files['xyz']))
        annotate_xyz_state(files['xyz'], charge, mult)

        if not self.args.geom_opt:
            files['sdf_all'], files['sdf_filtered'] = self._get_cmin_sdf_paths(name)
            self._init_cmin_output_files(files['sdf_all'], files['sdf_filtered'])
            success = self._run_cmin_minimization(
                files, charge, mult, name, source_sdf
            )
            return success, {k: str(v) for k, v in files.items()}

        # Geometry optimization is performed once, before the descriptor
        # workers, by the regular CMIN workflow.  QDESCP only consumes the
        # resulting SDF and runs the descriptor calculation here.
        return True, {k: str(v) for k, v in files.items()}
        
    def _run_cmin_minimization(self, files, charge, mult, conf_name, source_sdf):
        """Execute minimization using CMIN internals for one conformer."""
        if not self.args.geom_opt:
            mol = self._build_rdkit_mol_for_conf(str(files['xyz']), source_sdf, conf_name)
            if mol is None:
                return False
            store_charge_mult(mol, charge, mult)

            # Preserve the input geometry while still producing the standard CMIN SDF outputs.
            energy_kcal = (
                float(mol.GetProp("Energy"))
                if mol.HasProp("Energy")
                else 0.0
            )
            self._append_cmin_sdf(
                mol,
                str(files['sdf_all']),
                int(float(charge)),
                int(float(mult)),
                energy_kcal,
            )
            self._append_cmin_sdf(
                mol,
                str(files['sdf_filtered']),
                int(float(charge)),
                int(float(mult)),
                energy_kcal,
            )
            return True

        mol = self._build_rdkit_mol_for_conf(str(files['xyz']), source_sdf, conf_name)
        if mol is None:
            return False
        store_charge_mult(mol, charge, mult)

        runner = CMIN.__new__(CMIN)
        runner.args = copy.copy(self.args)
        # QDESCP's program selects the descriptor workflow (xTB or NMR). Its
        # initial geometry optimization always uses the default xTB/tblite
        # CMIN backend unless optimization is disabled with geom_opt=False.
        runner.args.program = "xtb"
        runner._validate_program()

        constraints = runner._build_famex_constraints(mol)
        opt_mol, energy_kcal, success = runner._optimize_with_famex(
            mol, conf_name, *resolve_charge_mult(charge, mult), constraints
        )
        if not success:
            return False

        self._write_xyz_from_mol(opt_mol, str(files['xyz']))
        self._append_cmin_sdf(
            opt_mol,
            str(files['sdf_all']),
            int(float(charge)),
            int(float(mult)),
            energy_kcal
        )
        self._append_cmin_sdf(
            opt_mol,
            str(files['sdf_filtered']),
            int(float(charge)),
            int(float(mult)),
            energy_kcal
        )
        return True

    def _build_rdkit_mol_for_conf(self, xyz_path, source_sdf, conf_name):
        """Build a connectivity-preserving RDKit mol for CMIN optimization."""
        template_mol = None
        key = (str(Path(source_sdf).resolve()), conf_name) if source_sdf else None
        if key in self._templates_by_name:
            template_mol = Chem.Mol(self._templates_by_name[key])
        if source_sdf and Path(source_sdf).suffix.lower() == '.sdf' and template_mol is None:
            try:
                mols = load_sdf(source_sdf)
                # OpenBabel and AQME XYZ conformers start at 1.
                conf_idx = extract_conf_index(conf_name) - 1
                if 0 <= conf_idx < len(mols):
                    template_mol = Chem.Mol(mols[conf_idx])
                else:
                    raise ValueError(f"Conformer {conf_name} is outside the SDF record range")
            except OSError:
                template_mol = None

        if template_mol is None:
            template_mol = Chem.MolFromXYZFile(xyz_path)
            if template_mol is None:
                return None

        rows = Path(xyz_path).read_text(encoding="utf-8").splitlines()
        count = int(rows[0])
        elements = [line.split()[0] for line in rows[2:2 + count]]
        coordinates = read_xyz_geometry(xyz_path)
        validate_geometry_order(template_mol, elements, coordinates)
        conf = template_mol.GetConformer()
        for i, (x, y, z) in enumerate(coordinates):
            conf.SetAtomPosition(i, (x, y, z))
        return refresh_atom_map_metadata(template_mol)

    def _write_xyz_from_mol(self, mol, xyz_path):
        write_xyz_with_state(mol, xyz_path)

    def _get_parent_name(self, name):
        """Collapse conformer names (e.g., mol_conf_3) to parent molecule name (mol)."""
        return name.rsplit("_conf_", 1)[0] if "_conf_" in name else name

    def _get_cmin_sdf_paths(self, name):
        # QDESCP owns its output directory, while the internal CMIN stage must
        # still expose the same CMIN/ layout as a standalone CMIN run.
        if self.args.destination is not None and str(self.args.destination).upper().endswith("QDESCP"):
            cmin_dir = Path(self.args.destination).parent / "CMIN"
        else:
            cmin_dir = set_destination(self, "CMIN")
        cmin_all_confs = cmin_dir / "All_confs"
        cmin_all_confs.mkdir(exist_ok=True, parents=True)
        parent = self._get_parent_name(name)
        return (
            cmin_all_confs / f"{parent}_all_confs.sdf",
            cmin_dir / f"{parent}.sdf",
        )

    def _append_cmin_sdf(self, mol, sdf_path, charge, mult, energy_kcal):
        pmol = PropertyMol(mol)
        pmol.SetProp("Energy", str(energy_kcal))
        pmol.SetProp("Real charge", str(charge))
        pmol.SetProp("Mult", str(mult))
        with open(sdf_path, "a", encoding="utf-8") as sdf_out:
            writer = Chem.SDWriter(sdf_out)
            write_mapped_sdf(writer, pmol)
            writer.close()

    def _init_cmin_output_files(self, sdf_all_path, sdf_filtered_path):
        """Initialize parent CMIN SDF outputs once per QDESCP run (overwrite behavior)."""
        key = (str(sdf_all_path), str(sdf_filtered_path))
        if key in self._initialized_cmin_outputs:
            return

        for path in [sdf_all_path, sdf_filtered_path]:
            if path.exists():
                path.unlink()
        self._initialized_cmin_outputs.add(key)


class qdescp:
    """Quantum Mechanical Descriptor Calculation and Processing.

    This class handles the generation and processing of quantum mechanical descriptors
    using xTB, as well as analyzes NMR data. It provides functionality for:
    
    - Running xTB calculations for descriptor generation
    - Processing NMR data from Gaussian calculations 
    - Managing Boltzmann averaging of properties
    - Creating ROBERT-compatible descriptor databases
    
    The class supports both single molecule calculations and batch processing of
    multiple structures from various input formats including SDF, PDB, XYZ and CSV files.

    Attributes:
        args: Configuration object holding all calculation parameters
        start_time: Timestamp of calculation start
    """

    def __init__(self, **kwargs):
        """Initialize QDESCP calculator with provided settings.
        
        Args:
            **kwargs: Keyword arguments for configuration including:
            - w_dir_main (str): Working directory path
            - destination (str): Output directory path  
            - program (str): Workflow to use ('xtb' by default, or 'nmr')
            - nprocs (int): Number of parallel processes
            - qdescp_atoms (list): Atoms/groups for atomic property calculation
            - robert (bool): Create ROBERT-compatible database
            - files (list): Input file paths
            - charge (int): Molecular charge
            - mult (int): Molecular multiplicity
            - qdescp_solvent (str): Solvent for ALPB model (not supported, stops the run)
            - boltz (bool): Calculate Boltzmann averages
            - geom_opt (bool): Run xTB optimization
        """
        self.start_time = time.time()
        self.success = True
        
        # Initialize configuration and components
        self.args = load_variables(kwargs, "qdescp")
        self.property_calc = PropertyCalculator(self.args)
        
        # Set up QDESCP run and check dependencies
        self, destination, smarts_targets, boltz_dir = self.qdescp_set_up()
        _ = check_dependencies(self)

        # full xTB workflow in QDESCP for descriptor generation and collection
        if self.args.program == "xtb":
            _ = self.qdescp_xtb_workflow(boltz_dir,destination,smarts_targets)

        # full NMR workflow in QDESCP for NMR prediction
        elif self.args.program == "nmr":
            _ = self.qdescp_nmr_workflow(boltz_dir)
        
        elapsed_time = round(time.time() - self.start_time, 2)
        self.args.log.write(f"\nTime QDESCP: {elapsed_time} seconds\n")
        self.args.log.finalize()
    

    def qdescp_xtb_workflow(self, boltz_dir, destination, smarts_targets):
        """Run the complete xTB workflow for descriptor generation and collection.
        
        This method handles the complete process of generating and collecting quantum
        mechanical descriptors using xTB, including:
        
        1. Initial input validation and setup
        2. Optional conformer generation for CSV inputs
        3. Automatic SMARTS pattern detection
        4. Parallel descriptor calculation
        5. Results collection and processing
        
        Args:
            boltz_dir (Path): Directory for Boltzmann-averaged results
            destination (Path): Main output directory
            smarts_targets (list): List of SMARTS patterns to match
            
        Note:
            - For CSV inputs, conformers are generated before descriptor calculation
            - When no SMARTS patterns are provided, they are auto-detected
            - Invalid SMARTS patterns (< 75% compatibility) are removed
            - Uses parallel processing for efficiency with reproducibility
        """

        # check whether the user have chosen the "input" or "files" option (QDESCP will use "files" from this point on)
        qdescp_files = self.initial_xtb_check()
        from_csv = len(qdescp_files) == 1 and Path(qdescp_files[0]).suffix.lower() == '.csv'

        self.args.log.write(f"\nStarting QDESCP-{self.args.program} with {len(qdescp_files)} job(s)\n")

        # if the files input is a CSV, first the program generates conformers
        if len(qdescp_files) == 1 and os.path.basename(qdescp_files[0]).split('.')[-1].lower() == 'csv':
            # CSVs with several SMILES_<name> columns run each column separately
            # and concatenate the descriptors at the end
            smiles_groups = self._get_csv_smiles_groups(qdescp_files[0])
            if smiles_groups:
                self.qdescp_multi_smiles_workflow(
                    qdescp_files[0], destination, boltz_dir, smarts_targets, smiles_groups
                )
                return
            qdescp_files = self.initial_csearch_run(destination, qdescp_files)

        if not qdescp_files:
            self.success = False
            return

        # Normalize PDB structures before both CMIN and the descriptor workers.
        # Keep the converted connectivity available until the entire run ends.
        with tempfile.TemporaryDirectory(prefix="aqme-qdescp-inputs-") as temp_dir:
            if not from_csv:
                qdescp_files = self._prepare_atom_numbers(qdescp_files, temp_dir, smarts_targets)
            qdescp_files = self._prepare_pdb_inputs(qdescp_files, temp_dir)
            if self.args.geom_opt:
                qdescp_files = self._run_qdescp_cmin(qdescp_files, destination)
                if len(qdescp_files) == 0:
                    self.args.log.write(
                        "\nx  WARNING! CMIN did not produce any optimized SDF files."
                    )
                    self.success = False
                    return
            else:
                qdescp_files = self._filter_sdf_conformers(qdescp_files, "descriptor calculation")
            if not qdescp_files:
                self.success = False
                return

            self.qdescp_descriptor_workflow(qdescp_files, destination, boltz_dir, smarts_targets)


    def _prepare_atom_numbers(self, files, temp_dir, targets):
        """Give XYZ/unmapped SDF inputs one-based identities on private copies.

        Do this before optimization/alignment so atom selections survive record
        sorting. CSV-generated ensembles must still use explicit SMILES maps.
        Existing or partial maps always take precedence over coordinate rows.
        """
        numbers = extract_numeric_mapping(targets)
        if not numbers:
            return files
        prepared = []
        for index, file in enumerate(files):
            suffix = Path(file).suffix.lower()
            if suffix not in ('.sdf', '.xyz'):
                prepared.append(file)
                continue
            sdf_file = Path(temp_dir) / 'numbered-sdf' / str(index) / Path(file).with_suffix('.sdf').name
            if suffix == '.xyz':
                mols = self._load_xyz_for_atom_numbers(file, sdf_file)
            else:
                try:
                    mols = load_sdf(file)
                except (OSError, ValueError, RuntimeError):
                    # The regular input filter reports and skips unusable files.
                    prepared.append(file)
                    continue
            if not mols or any(mol is None or mol.GetNumAtoms() == 0 for mol in mols):
                prepared.append(file)
                continue
            for mol in mols:
                apply_atom_map_to_mol(
                    mol, mol.GetProp('AQME_ATOM_MAP') if mol.HasProp('AQME_ATOM_MAP') else None,
                    mol.GetProp('SMILES_INPUT') if mol.HasProp('SMILES_INPUT') else None,
                )
            if any(atom.GetAtomMapNum() for mol in mols for atom in mol.GetAtoms()):
                prepared.append(file)
                continue
            if any(getattr(self.args, f'constraints_{kind}', [])
                   for kind in ('atoms', 'dist', 'angle', 'dihedral')) or self.args.aromatic_int:
                self._error_exit('QDESCP constraints require explicit atom-map labels in the input structure.')
            for record, mol in enumerate(mols, start=1):
                if min(numbers) < 1 or max(numbers) > mol.GetNumAtoms():
                    self._error_exit(
                        f'Atom numbers {sorted(numbers)} are outside the one-based atom range '
                        f'1..{mol.GetNumAtoms()} in {Path(file).name}, record {record}.'
                    )
                for atom in mol.GetAtoms():
                    atom.SetAtomMapNum(atom.GetIdx() + 1)
                # Reading a fully mapped SDF can make equivalent H atoms look
                # stereochemically distinct. Retain the graph/stereo perceived
                # before numbering for conformer alignment.
                mol.SetProp('AQME_NUMBERED_SMILES', Chem.MolToSmiles(mol))
            sdf_file.parent.mkdir(parents=True, exist_ok=True)
            with Chem.SDWriter(str(sdf_file)) as writer:
                for mol in mols:
                    write_mapped_sdf(writer, mol)
            self.args.log.write(f'\no  Using one-based {suffix[1:].upper()} atom numbers for {Path(file).name}.')
            prepared.append(str(sdf_file))
        return prepared

    def _load_xyz_for_atom_numbers(self, file, sdf_file):
        """Perceive connectivity while checking every frame's original row order."""
        sdf_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            states = xyz_frame_states(file)
            subprocess.run(
                ['obabel', '-ixyz', str(file), '-osdf', f'-O{sdf_file}'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
            mols = load_sdf(sdf_file)
            if not mols or len(mols) != len(states):
                raise ValueError('XYZ conversion changed the number of frames')
            with open(file, encoding='utf-8') as geometry:
                for record, (mol, (charge, mult)) in enumerate(zip(mols, states), start=1):
                    if mol is None:
                        raise ValueError(f'Invalid converted XYZ frame {record}')
                    header = next(line for line in geometry if line.strip())
                    block = [header, next(geometry)]
                    block.extend(next(geometry) for _ in range(int(header.strip())))
                    original = Chem.MolFromXYZBlock(''.join(block))
                    if original is None:
                        raise ValueError(f'Invalid XYZ geometry in frame {record}')
                    positions = original.GetConformer().GetPositions()
                    validate_geometry_order(mol, [atom.GetSymbol() for atom in original.GetAtoms()], positions)
                    # SDF conversion rounds coordinates to four decimal places.
                    # Checking positions also detects swaps of same-element atoms.
                    if not np.allclose(mol.GetConformer().GetPositions(), positions, rtol=0, atol=5.1e-5):
                        raise ValueError(f'XYZ conversion changed atom order or coordinates in frame {record}')
                    store_charge_mult(mol, *resolve_charge_mult(
                        self.args.charge, self.args.mult, file_charge=charge, file_mult=mult,
                    ))
            return mols
        except (OSError, ValueError, RuntimeError, StopIteration, subprocess.CalledProcessError) as exc:
            self._error_exit(f'Could not convert numbered XYZ input {file} to SDF: {exc}')

    def _prepare_pdb_inputs(self, files, temp_dir):
        """Convert PDB inputs to private SDF files, preserving source files."""
        prepared = []
        for index, file in enumerate(files):
            if Path(file).suffix.lower() != ".pdb":
                prepared.append(file)
                continue
            sdf_file = Path(temp_dir) / str(index) / Path(file).with_suffix(".sdf").name
            sdf_file.parent.mkdir()
            try:
                subprocess.run(
                    ["obabel", "-ipdb", str(file), "-osdf", f"-O{sdf_file}"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                )
                mols = load_sdf(sdf_file)
                if not mols or any(mol is None for mol in mols):
                    raise ValueError("the converted SDF has no valid molecular structure")
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                self._error_exit(f"Could not convert PDB input {file} to SDF: {exc}")
            prepared.append(str(sdf_file))
        return prepared


    def _filter_sdf_conformers(self, files, stage):
        """Keep usable structure files; an empty molecule must not abort a batch."""
        valid = []
        for file in files:
            if Path(file).suffix.lower() != '.sdf':
                valid.append(file)
                continue
            try:
                usable = Path(file).stat().st_size > 0 and any(
                    mol is not None and mol.GetNumAtoms() > 0 and mol.GetNumConformers() > 0
                    and np.isfinite(mol.GetConformer().GetPositions()).all()
                    for mol in Chem.SDMolSupplier(str(file), removeHs=False, sanitize=False)
                )
            except (OSError, ValueError, RuntimeError):
                usable = False
            if usable:
                valid.append(file)
            else:
                self.args.log.write(
                    f"\nx  WARNING! No usable conformers in {Path(file).name}; "
                    f"skipping this molecule before {stage}. Its row will be excluded "
                    "from the descriptor CSVs."
                )
        return valid


    def qdescp_descriptor_workflow(self, qdescp_files, destination, boltz_dir, smarts_targets):
        """Calculate the descriptors of a set of structure files and collect them.

        Args:
            qdescp_files (list): SDF/PDB/XYZ files used to calculate descriptors
            destination (Path): Folder where the xTB/JSON results are stored
            boltz_dir (Path): Directory for Boltzmann-averaged results
            smarts_targets (list): List of SMARTS patterns to match
        """
        # obtaining mols from input files that will be used to set up atomic descriptors
        mol_list = get_mols_qdescp(qdescp_files)

        # obtaing SMARTS patterns from the input files automatically if no patterns are provided
        if len(smarts_targets) == 0 and len(qdescp_files) > 1:
            smarts_targets = auto_pattern(mol_list,smarts_targets)
            if len(smarts_targets) > 0:
                self.args.log.write(f"\no  Common atoms/groups found in all molecules (repeated once in each): {smarts_targets}")

        # Validate atom mapping consistency only if numeric mapping mode is active
        mapping_numbers = extract_numeric_mapping(smarts_targets)
        if mapping_numbers:
            if not validate_atom_mapping_consistency(
                qdescp_files,
                mapping_numbers,
                extract_smiles_from_file,
                self.args.log
            ):
                self.args.log.finalize()
                sys.exit(1)

        # Delete a SMARTS pattern if it is not compatible with more than 75% of the sdf files
        if len(smarts_targets) > 0:
            smarts_targets = remove_invalid_smarts(self,mol_list,smarts_targets)

        # Preflight: if constraints specified, verify atom map numbers exist in all files
        has_const = any(getattr(self.args, f'constraints_{x}', None)
                for x in ['atoms', 'dist', 'angle', 'dihedral']) or \
                bool(getattr(self.args, 'aromatic_int', None))
        if has_const:
            for f_check in qdescp_files:
                ref_mols = mol_from_sdf_or_mol_or_mol2(f_check, "cmin", self.args)
                if not ref_mols:
                    continue
                map_to_idx_check = {
                    atom.GetAtomMapNum(): atom.GetIdx() + 1
                    for atom in ref_mols[0].GetAtoms()
                    if atom.GetAtomMapNum() > 0
                }
                if not map_to_idx_check:
                    self.args.log.write(
                        "\nx  Constraints were specified but no atom map numbers were found "
                        "in the molecule. Constraint indices must correspond to atom map numbers "
                        "(e.g. use [C:1][N:2] and pass [1,2,...] as constraints). Stopping."
                    )
                    self.args.log.finalize()
                    sys.exit(1)
                for attr, n in [('constraints_atoms', 1), ('constraints_dist', 2),
                                ('constraints_angle', 3), ('constraints_dihedral', 4)]:
                    for c in getattr(self.args, attr, []):
                        indices = list(c)[:n] if isinstance(c, (list, tuple, np.ndarray)) else [c]
                        for idx in indices:
                            if int(idx) not in map_to_idx_check:
                                self.args.log.write(
                                    f"\nx  Constraint index {int(idx)} does not correspond to any "
                                    f"atom map number in the molecule. Constraint indices must match "
                                    f"atom map numbers (e.g. [C:1], [N:2]). Available map numbers: "
                                    f"{sorted(map_to_idx_check.keys())}. Stopping."
                                )
                                self.args.log.finalize()
                                sys.exit(1)

        # Get descriptors (denovo, interpret, full)
        descp_dict = collect_descp_lists()

        # run all the calculations to generate xTB outputs and JSON files with descriptors

        self.args.invalid_calcs = [] # keep track of unvalid calcs
        self._descriptor_sdf_by_source = {}
        self._conformer_owner_by_source = {
            str(Path(file).resolve()): self._get_molecule_name(file)
            for file in qdescp_files
        }
        self._conformer_results = {
            name: [] for name in self._conformer_owner_by_source.values()
        }
        self._boltz_code_names = {}
        bar = IncrementalBar("\no  Number of finished jobs from QDESCP", max=len(qdescp_files))

        # multiprocessing to accelerate and make QDESCP reproducible (since xTB uses 1 processor to be reproducible)
        if not self.args.debug: # errors and try/excepts are not shown in multithreading
            with futures.ThreadPoolExecutor(max_workers=self.args.nprocs) as executor:
                # Prepare files in input order and use one shared pool for all
                # conformers, including those belonging to a single input SDF.
                future_tasks = []
                for file in qdescp_files:
                    for job in self._prepare_descriptor_jobs(file, destination):
                        future_tasks.append((executor.submit(
                            run_with_log_buffer, self._run_descriptor_job,
                            self.args.log, job, destination, descp_dict['atom_props'], smarts_targets,
                        ), job['last']))
                
                # Wait for all tasks to complete
                futures.wait([future for future, _ in future_tasks], return_when=futures.ALL_COMPLETED)

                # Handle results & exceptions
                for future, last in future_tasks:
                    try:
                        if emit_task_log(future.result(), self.args.log) is False:
                            self.success = False
                    except Exception as e:
                        self.success = False
                        self.args.log.write(f"QDESCP raised an exception: {e}\n")
                    finally:
                        if last:
                            bar.next()

                # When this point is reached, ALL tasks have finished (successfully or not)
        else:
            for file in qdescp_files:
                _ = self.gather_files_and_run(destination, file, descp_dict['atom_props'], smarts_targets, bar)

        bar.finish()

        if self.args.boltz:
            #AQME-ROBERT workflow: Combines the descriptor data from qdescp CSVs with the input CSV and saves the result.
            _ = self.get_boltz_n_save_csv(destination,qdescp_files,descp_dict,boltz_dir,smarts_targets)


    def _prepare_descriptor_jobs(self, file, destination):
        """Prepare conformers serially so preserved CMIN SDF records stay ordered."""
        try:
            path = Path(file)
            xyzs, charges, mults = self._get_conformer_data(file, path.stem, path.suffix[1:])
            if not xyzs or len(xyzs) != len(charges) or len(xyzs) != len(mults):
                raise ValueError(f"No complete conformer geometries/charge/multiplicity for {file}")
        except Exception as exc:
            if file not in self.args.invalid_calcs:
                self.args.invalid_calcs.append(file)
            yield {'file': file, 'first': True, 'last': True, 'prepared': (None, [], exc)}
            return
        jobs = []
        for index, (xyz, charge, mult) in enumerate(zip(xyzs, charges, mults)):
            name = Path(xyz).stem
            prepared = run_with_log_buffer(self.run_opt_xtb, self.args.log, file, xyz, charge, mult, name, destination)
            jobs.append({'file': file, 'xyz': xyz, 'charge': charge, 'mult': mult, 'name': name,
                         'first': index == 0, 'last': index == len(xyzs) - 1, 'prepared': prepared})
        # A descriptor worker may read the parent CMIN SDF, so finish every
        # ordered append for this molecule before launching its workers.
        yield from jobs


    def _run_descriptor_job(self, job, destination, atom_props, smarts_targets):
        if job['first']:
            self.args.log.write(f"\n\n   ----- {Path(job['file']).stem} -----")
        prepared = emit_task_log(job['prepared'], self.args.log)
        return self._process_single_conformer(
            destination, job['file'], job['xyz'], job['charge'], job['mult'], job['name'],
            atom_props, smarts_targets, prepared_properties=prepared,
        )


    def initial_xtb_check(self):
        """Validate and process input file selection.
        
        This method:
        1. Checks if input is provided via --input or --files
        2. Validates file formats and paths
        3. Converts input to standardized file list
        
        Returns:
            list: List of validated input file paths
            
        Raises:
            SystemExit: If no valid files are found or formats are invalid
        """
        
        valid_input = True
        qdescp_files = []
        valid_extensions = ["csv", "sdf", "pdb", "xyz"]

        if self.args.files == [] and self.args.input != '':
            if self.args.input[0] == '[' or isinstance(self.args.input, list):
                self.args.log.write(f"\nx  The 'input' option was specified as a list! Please provide only the PATH or name of the CSV (i.e. --input test.csv)")
                valid_input = False
            # Normalize `input` so it can behave like `files` for structure inputs.
            qdescp_files = get_files(self.args.input)
        elif self.args.files == []:
            self.args.log.write(
                f'\nx  No files were found! Please provide the correct PATH to your input files '
                f'(i.e. --files "*.sdf")'
            )
            valid_input = False
        else:
            qdescp_files = self.args.files

        if valid_input:
            if len(qdescp_files) == 0:
                self.args.log.write(
                    f'\nx  No files were found! Please provide the correct PATH to your input files '
                    f'(i.e. --files "*.sdf")'
                )
                valid_input = False
            else:
                file_extensions = {
                    os.path.basename(file).split('.')[-1].lower()
                    for file in qdescp_files
                }
                if not file_extensions.issubset(valid_extensions):
                    first_ext = os.path.basename(qdescp_files[0]).split('.')[-1].lower()
                    self.args.log.write(
                        f"\nx  The format used ({first_ext}) is not compatible with QDESCP! "
                        f"Formats accepted: csv, sdf, pdb, xyz"
                    )
                    valid_input = False
                if "csv" in file_extensions and len(qdescp_files) != 1:
                    self.args.log.write(
                        f"\nx  The CSV input option accepts a single file only! "
                        f"Please provide one CSV with code_name and SMILES columns "
                        f"(i.e. --input test.csv)"
                    )
                    valid_input = False

        if not valid_input:
            self.args.log.finalize()
            sys.exit(1)

        try:
            validate_input_stems(qdescp_files)
        except ValueError as exc:
            self._error_exit(str(exc))
        self.args.files = qdescp_files
        return qdescp_files

    def _get_csv_smiles_groups(self, csv_path):
        """Return the SMILES_<name> columns of a CSV as (column, suffix) tuples.

        An empty list means that the CSV uses a single plain SMILES column.
        The run stops if the SMILES columns cannot be handled (i.e. several
        plain SMILES columns, or a plain SMILES column mixed with SMILES_<name>).
        """
        if not os.path.exists(csv_path):
            self._error_exit(
                f"The csv_name provided ({csv_path}) does not exist! Please specify this name correctly"
            )
        try:
            _, suffixed_cols = get_smiles_columns(read_csv_header(csv_path))
        except ValueError as exc:
            self._error_exit(str(exc))
        return suffixed_cols


    def _default_csearch_destination(self, destination):
        """CSEARCH folder used for the conformers generated from a QDESCP CSV."""
        if f'{os.path.basename(destination).upper()}' == 'QDESCP':
            return Path(os.path.dirname(destination)).joinpath('CSEARCH')
        return Path(destination).joinpath('CSEARCH')


    def _default_cmin_destination(self, destination):
        """CMIN folder used for the geometries optimized inside QDESCP."""
        destination = Path(destination)
        if destination.name.upper() == "QDESCP":
            return destination.parent / "CMIN"
        return destination


    def _new_workflow_directory(self, destination):
        """Reserve a fresh output directory without deleting earlier work."""
        destination = Path(destination)
        candidate = destination
        index = 1
        while True:
            try:
                candidate.mkdir(parents=True)
                return candidate
            except FileExistsError:
                candidate = destination.with_name(f"{destination.name}_{index}")
                index += 1


    def _prepare_multi_smiles_groups(self, input_csv, destination, smiles_groups):
        """Write one single-SMILES CSV per SMILES_<name> column.

        Rows with the same SMILES (and the same per-row CSEARCH settings) are
        calculated only once, and their descriptors are later copied to all
        the rows that share them.

        Returns:
            list: One dict per SMILES column with the information of its run
        """
        try:
            df_input = fix_cols_names(pd.read_csv(input_csv))
        except ValueError as exc:
            self._error_exit(str(exc))
        if 'code_name' not in df_input.columns:
            self._error_exit("The CSV used as QDESCP input must contain a code_name column.")
        df_input['code_name'] = df_input['code_name'].astype(str)
        settings_cols = [col for col in MULTI_SMILES_SETTINGS_COLS if col in df_input.columns]

        def _is_filled(value):
            return not (pd.isna(value) or str(value).strip() == '' or str(value).strip().lower() == 'nan')

        groups = []
        for smiles_col, suffix in smiles_groups:
            missing = [
                row['code_name'] for _, row in df_input.iterrows()
                if _is_filled(row['code_name']) and not _is_filled(row[smiles_col])
            ]
            if missing:
                self._error_exit(
                    f'Not all the cells of the {smiles_col} column are filled! Please make sure '
                    f'that every structure in "{os.path.basename(input_csv)}" has its '
                    f'corresponding SMILES (missing for: {", ".join(missing)}).'
                )

            group_dest = self._new_workflow_directory(Path(destination) / suffix)

            key_to_code, group_rows, row_codes = {}, [], []
            for _, row in df_input.iterrows():
                # fully blank rows (i.e. trailing empty rows from Excel) are skipped
                if not _is_filled(row[smiles_col]):
                    row_codes.append(None)
                    continue
                smiles = str(row[smiles_col]).strip()
                key = (smiles,) + tuple(str(row[col]) for col in settings_cols)
                if key not in key_to_code:
                    key_to_code[key] = row['code_name']
                    group_rows.append(
                        {'code_name': row['code_name'], 'SMILES': smiles,
                         **{col: row[col] for col in settings_cols}}
                    )
                row_codes.append(key_to_code[key])

            input_cols = ['code_name', 'SMILES'] + settings_cols
            group_csv = group_dest.joinpath(f"{Path(input_csv).stem}_{suffix}.csv")
            pd.DataFrame(group_rows, columns=input_cols).to_csv(group_csv, index=False)

            groups.append({
                'column': smiles_col,
                'suffix': suffix,
                'csv': str(group_csv),
                'destination': group_dest,
                'boltz_dir': group_dest.joinpath('boltz'),
                'input_cols': input_cols,
                'row_codes': row_codes,
            })
        return groups


    def qdescp_multi_smiles_workflow(self, input_csv, destination, boltz_dir, smarts_targets, smiles_groups):
        """Run QDESCP on a CSV with several SMILES_<name> columns.

        The structures of each SMILES column are generated (CSEARCH) and
        optimized (CMIN, if geom_opt) one column after the other, then the
        descriptors of each column are calculated and saved in separate CSVs
        (inside QDESCP/<name>). Finally, the descriptors of all the columns are
        concatenated next to the original CSV columns, adding the _<name>
        suffix of their SMILES column (i.e. 'HOMO' from SMILES_sub -> 'HOMO_sub').

        Args:
            input_csv (str): CSV with code_name and SMILES_<name> columns
            destination (Path): Main QDESCP output directory
            boltz_dir (Path): Main Boltzmann directory (unused, each column has its own)
            smarts_targets (list): SMARTS patterns requested by the user
            smiles_groups (list): (column, suffix) tuples of the SMILES columns
        """
        self.args.log.write(
            f"\no  {len(smiles_groups)} SMILES columns found "
            f"({', '.join(col for col, _ in smiles_groups)}), their descriptors will be "
            "calculated separately and concatenated at the end"
        )
        groups = self._prepare_multi_smiles_groups(input_csv, destination, smiles_groups)

        # 1. generate the structures of each SMILES column
        csearch_root = self._new_workflow_directory(
            self._default_csearch_destination(destination)
        )
        for group in groups:
            self.args.log.write(f"\n   ----- CSEARCH for {group['column']} -----")
            group['files'] = self.initial_csearch_run(
                group['destination'], [group['csv']],
                destination_csearch=csearch_root.joinpath(group['suffix']),
            )

        # 2. optimize the structures of each SMILES column with CMIN
        if self.args.geom_opt:
            cmin_root = self._default_cmin_destination(destination)
            for group in groups:
                if not group['files']:
                    continue
                self.args.log.write(f"\n   ----- CMIN for {group['column']} -----")
                group['files'] = self._run_qdescp_cmin(
                    group['files'], group['destination'],
                    cmin_destination=cmin_root.joinpath(group['suffix']),
                )
                if len(group['files']) == 0:
                    self.args.log.write(
                        f"\nx  WARNING! CMIN did not produce any optimized SDF files for {group['column']}."
                    )

        # 3. calculate the descriptors and write the CSVs of each SMILES column
        # (inside its QDESCP/<name> folder)
        if not any(group['files'] for group in groups):
            self.success = False
        for group in groups:
            if not group['files']:
                continue
            self.args.log.write(f"\n   ----- Descriptors for {group['column']} -----")
            group['boltz_dir'].mkdir(exist_ok=True, parents=True)
            self.args.csv_name = group['csv']
            self._qdescp_output_dir = group['destination']
            try:
                self.qdescp_descriptor_workflow(
                    group['files'], group['destination'], group['boltz_dir'],
                    list(smarts_targets),
                )
            finally:
                self._qdescp_output_dir = None

        # 4. concatenate the descriptors of all the SMILES columns
        self.args.csv_name = input_csv
        if Path(boltz_dir).exists() and not any(Path(boltz_dir).iterdir()):
            Path(boltz_dir).rmdir()
        if self.args.boltz:
            self._merge_multi_smiles_outputs(input_csv, groups)


    def _merge_multi_smiles_outputs(self, input_csv, groups):
        """Concatenate the descriptor CSVs of each SMILES_<name> column.

        All the columns of the original CSV are kept, and the descriptors of
        each SMILES column are added with the _<name> suffix.
        """
        name_db = 'ROBERT' if self.args.robert else 'Descriptors'
        input_df = fix_cols_names(pd.read_csv(input_csv))
        for key in ('charge', 'mult'):
            if key in input_df and getattr(self.args, key, None) is not None:
                input_df[key] = getattr(self.args, key)
        csv_basename = os.path.basename(input_csv)
        paths = self._setup_output_paths(name_db, csv_basename)

        for level in ['full', 'denovo', 'interpret']:
            merged_df = input_df.copy()
            complete_rows = pd.Series(True, index=input_df.index)
            for group in groups:
                level_csv = Path(group['destination']).joinpath(
                    f"AQME-{name_db}_{level}_{os.path.basename(group['csv'])}"
                )
                if not level_csv.exists():
                    complete_rows[:] = False
                    self.args.log.write(
                        f"\nx  WARNING! {level_csv.name} was not generated, no descriptors "
                        f"from {group['column']} will be included in {os.path.basename(paths[level])}."
                    )
                    continue
                group_df = pd.read_csv(level_csv)
                group_df['code_name'] = group_df['code_name'].astype(str)
                descp_cols = [col for col in group_df.columns if col not in group['input_cols']]
                group_df = group_df.drop_duplicates('code_name').set_index('code_name')[descp_cols]
                complete_rows &= pd.Series(
                    [str(code) in group_df.index for code in group['row_codes']], index=input_df.index
                )
                group_df.columns = [f"{col}_{group['suffix']}" for col in descp_cols]
                group_df = group_df.reindex(group['row_codes'])
                group_df.index = merged_df.index
                merged_df = pd.concat([merged_df, group_df], axis=1)
            if level == 'full' and not complete_rows.all():
                skipped = input_df.loc[~complete_rows, 'code_name'].astype(str).tolist()
                self.args.log.write(
                    f"\nx  WARNING! Excluding rows without descriptors for every SMILES column: {', '.join(skipped)}."
                )
                if not complete_rows.any():
                    self.success = False
            merged_df.loc[complete_rows].to_csv(
                paths[level], index=None, header=True, float_format=QDESCP_CSV_FLOAT_FORMAT
            )

        self._log_success(name_db, csv_basename)


    def initial_csearch_run(self, destination, qdescp_files, destination_csearch=None):
        """Generate conformers from SMILES in CSV input.
        
        This method:
        1. Validates CSV input file existence
        2. Sets up conformer search parameters
        3. Runs RDKit conformer generation
        4. Processes and validates generated conformers
        
        Args:
            destination (Path): Output directory path
            qdescp_files (list): List of input files (expecting single CSV)
            destination_csearch (Path, optional): CSEARCH folder; defaults to
            CSEARCH next to the QDESCP folder.
            
        Returns:
            list: Paths to generated conformer files
            
        Raises:
            SystemExit: If the input CSV is missing or invalid
        """
        
        if not os.path.exists(qdescp_files[0]):
            self.args.log.write(f"\nx  The csv_name provided ({qdescp_files[0]}) does not exist! Please specify this name correctly")
            self.args.log.finalize()
            sys.exit(1)
        # the default number of conformers is reduced to 5 unless overwritten by the user
        if self.args.sample == 25:
            sample_qdescp = 5
        else:
            sample_qdescp = self.args.sample

        # sets the csv_name variable to create the AQME-ROBERT descriptor file
        self.args.csv_name = qdescp_files[0]
        self.args._qdescp_csearch_sample = sample_qdescp

        if destination_csearch is None:
            destination_csearch = self._default_csearch_destination(destination)

        destination_csearch = self._new_workflow_directory(destination_csearch)

        csearch_kwargs = {
            "program": "rdkit",
            "input": f'{self.args.csv_name}',
            "sample": sample_qdescp,
            "destination": f'{destination_csearch}',
            "nprocs": self.args.nprocs,
            "auto_sample": self.args.auto_sample,
            "ff": self.args.ff,
            "single_system": self.args.single_system,
        }

        # Propagate constraints to CSEARCH so QDESCP-generated conformers follow
        # the same constraint behavior as standalone CSEARCH/CMIN runs.
        for arg_name in [
            "constraints_atoms",
            "constraints_dist",
            "constraints_angle",
            "constraints_dihedral",
            "aromatic_int",
        ]:
            arg_value = getattr(self.args, arg_name, None)
            if arg_value not in (None, [], ""):
                csearch_kwargs[arg_name] = arg_value

        # overwrites charge/mult if the user specifies values
        if self.args.charge is not None:
            csearch_kwargs["charge"] = self.args.charge
        if self.args.mult is not None:
            csearch_kwargs["mult"] = self.args.mult
        with nested_call():
            CSEARCH(**csearch_kwargs)

        # Use only molecules from the input CSV and create aliases for rows
        # sharing canonical conformers but carrying different atom-map metadata.
        csearch_files = glob.glob(f'{destination_csearch}/*.sdf')
        qdescp_files = []
        df_qdescp = self._read_qdescp_csv()
        qdescp_files = self._collect_qdescp_csearch_files(
            destination_csearch, csearch_files, df_qdescp
        )
        if len(qdescp_files) == 0:
            self.args.log.write(f"\nx  WARNING! The CSEARCH conformational search did not produce any results.")

        return qdescp_files

    def _run_qdescp_cmin(self, qdescp_files, destination, cmin_destination=None):
        """Run the regular CMIN workflow and return its generated SDF files."""
        qdescp_files = self._filter_sdf_conformers(qdescp_files, "CMIN")
        if not qdescp_files:
            return []
        if cmin_destination is None:
            cmin_destination = self._default_cmin_destination(destination)
        cmin_destination = Path(cmin_destination)

        cmin_kwargs = {
            "files": qdescp_files,
            "destination": str(cmin_destination),
            "program": self.args.program or "xtb",
            "charge": self.args.charge,
            "mult": self.args.mult,
            "nprocs": self.args.nprocs,
            "constraints_atoms": self.args.constraints_atoms,
            "constraints_dist": self.args.constraints_dist,
            "constraints_angle": self.args.constraints_angle,
            "constraints_dihedral": self.args.constraints_dihedral,
            "aromatic_int": self.args.aromatic_int,
            "ewin_cmin": self.args.ewin_cmin,
            "initial_energy_threshold": self.args.initial_energy_threshold,
            "energy_threshold": self.args.energy_threshold,
            "rms_threshold": self.args.rms_threshold,
            "opt_fmax": self.args.opt_fmax,
            "opt_steps": self.args.opt_steps,
            "heavyonly": self.args.heavyonly,
            "auto_cluster": self.args.auto_cluster,
            "freq": self.args.freq,
            "target": self.args.target,
        }
        with nested_call():
            CMIN(**cmin_kwargs)

        optimized_files = []
        for source_file in qdescp_files:
            optimized_name = cmin_output_name(Path(source_file).stem, cmin_kwargs["program"])
            optimized_file = cmin_destination / f"{optimized_name}{self.args.output}"
            if optimized_file.exists():
                try:
                    optimized_mols = load_sdf(str(optimized_file))
                    if not any(mol is not None for mol in optimized_mols):
                        raise OSError("CMIN output contains no valid molecule")
                except Exception as exc:
                    self.args.log.write(
                        f"\nx  WARNING! {optimized_file.name} was not a valid CMIN output "
                        f"and will be skipped: {exc}"
                    )
                    continue
                optimized_files.append(str(optimized_file))
                if not hasattr(self, '_source_code_names'):
                    self._source_code_names = {}
                self._source_code_names[str(optimized_file.resolve())] = self._get_molecule_name(source_file)
            else:
                self.args.log.write(
                    f"\nx  WARNING! CMIN did not generate {optimized_file.name}; "
                    "this structure will be skipped by QDESCP."
                )
        return optimized_files


    def _read_qdescp_csv(self):
        """Read and validate the CSV used to generate QDESCP conformers."""
        try:
            check_duplicate_smiles_columns(self.args.csv_name)
        except ValueError as exc:
            self._error_exit(str(exc))
        df_qdescp = fix_cols_names(self._read_input_csv())
        if 'code_name' not in df_qdescp.columns or 'SMILES' not in df_qdescp.columns:
            self._error_exit(
                "The CSV used as QDESCP input must contain code_name and SMILES columns."
            )

        # Stop right away (before conformer generation starts) if the SMILES
        # column has fewer filled cells than any other column, i.e. some rows
        # are missing their SMILES while other columns of that same row are
        # filled in (a fully blank row is not treated as an error).
        def _filled_mask(series):
            return series.apply(
                lambda v: not (pd.isna(v) or str(v).strip() == '' or str(v).strip().lower() == 'nan')
            )

        smiles_filled = _filled_mask(df_qdescp['SMILES'])
        for col in df_qdescp.columns.drop('SMILES'):
            col_filled = _filled_mask(df_qdescp[col])
            if col_filled.sum() > smiles_filled.sum():
                missing_rows = df_qdescp.index[~smiles_filled & col_filled]
                code_names = df_qdescp.loc[missing_rows, 'code_name'].astype(str).tolist()
                self._error_exit(
                    'Not all the cells of the SMILES column are filled! Please make sure '
                    f'that every structure in "{os.path.basename(self.args.csv_name)}" has its '
                    f'corresponding SMILES (missing for: {", ".join(code_names)}).'
                )

        df_qdescp['code_name'] = df_qdescp['code_name'].astype(str)
        return df_qdescp


    def _read_input_csv(self):
        """Reuse a CSV within this run, invalidating it when the file changes."""
        path = Path(self.args.csv_name).resolve()
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        cached = getattr(self, '_input_csv_cache', None)
        if cached is None or cached[0] != key:
            cached = (key, fix_cols_names(pd.read_csv(path)))
            self._input_csv_cache = cached
        return cached[1].copy()


    def _get_qdescp_input_rows(self, df_qdescp):
        """Build canonical generation keys and row-specific metadata."""
        input_rows = []
        smiles_col_idx = df_qdescp.columns.get_loc('SMILES')
        for row_idx, row in df_qdescp.iterrows():
            smiles = row['SMILES']
            if pd.isna(smiles) or str(smiles).lower() == 'nan':
                continue
            metadata = smiles_metadata_for_csearch(str(smiles), self.args.log)
            original_sample = self.args.sample
            self.args.sample = getattr(
                self.args, '_qdescp_csearch_sample', self.args.sample
            )
            try:
                mol_config = generate_mol_from_csv(
                    self.args, df_qdescp, row_idx, smiles_col_idx
                )
            finally:
                self.args.sample = original_sample
            input_rows.append({
                'code_name': str(row['code_name']),
                'generation_key': _dedup_key_from_mol_config(mol_config),
                'metadata': metadata,
            })
        return input_rows


    def _qdescp_alias_path(self, destination_csearch, source_file, source_code, target_code):
        """Create an alias SDF path while preserving the conformer suffix."""
        source_base = os.path.basename(source_file)
        if source_code is not None and source_base.startswith(f"{source_code}_"):
            alias_base = f"{target_code}_{source_base[len(source_code) + 1:]}"
        else:
            alias_base = f"{target_code}_rdkit.sdf"
        return Path(destination_csearch).joinpath(alias_base)


    def _write_qdescp_alias_sdf(self, source_file, alias_file, metadata):
        """Copy conformers and replace row-specific SMILES/map metadata."""
        alias_file = Path(alias_file)
        supplier = list(Chem.SDMolSupplier(
            str(source_file), removeHs=False, sanitize=False
        ))
        writer = Chem.SDWriter(str(alias_file))
        source_stem = Path(source_file).stem
        alias_stem = alias_file.stem
        for i, mol in enumerate(supplier):
            if mol is None:
                continue
            mol_name = mol.GetProp('_Name') if mol.HasProp('_Name') else ''
            if mol_name.startswith(source_stem):
                mol_name = f"{alias_stem}{mol_name[len(source_stem):]}"
            else:
                mol_name = f"{alias_stem}_conf_{i + 1}"
            mol.SetProp('_Name', mol_name)
            same_input = mol.HasProp('SMILES_INPUT') and mol.GetProp('SMILES_INPUT') == str(metadata['original_smiles'])
            if not same_input:
                for atom in mol.GetAtoms():
                    atom.SetAtomMapNum(0)
            mol.SetProp('SMILES', str(metadata['canonical_smiles']))
            mol.SetProp('_AQME_CANONICAL_SMILES', str(metadata['canonical_smiles']))
            mol.SetProp('_AQME_ORIGINAL_SMILES', str(metadata['original_smiles']))
            mol.SetProp('SMILES_INPUT', str(metadata['original_smiles']))
            if metadata['atom_map']:
                mol.SetProp('AQME_ATOM_MAP', str(metadata['atom_map']))
                apply_atom_map_to_mol(
                    mol,
                    metadata['atom_map'],
                    metadata.get('original_smiles'),
                )
            elif mol.HasProp('AQME_ATOM_MAP'):
                mol.ClearProp('AQME_ATOM_MAP')
            write_mapped_sdf(writer, mol)
        writer.close()


    def _collect_qdescp_csearch_files(self, destination_csearch, csearch_files, df_qdescp):
        """Return one SDF per CSV row, aliasing duplicate generation results."""
        input_rows = self._get_qdescp_input_rows(df_qdescp)
        generated_by_code = {row['code_name']: [] for row in input_rows}
        generation_key_to_files = {}
        file_to_code = {}
        rows_by_name = sorted(input_rows, key=lambda row: len(row['code_name']), reverse=True)

        for file in sorted(self._filter_sdf_conformers(csearch_files, "CMIN/descriptors")):
            file_base = os.path.basename(file)
            for row in rows_by_name:
                if file_base.startswith(f"{row['code_name']}_"):
                    generated_by_code[row['code_name']].append(file)
                    generation_key_to_files.setdefault(row['generation_key'], []).append(file)
                    file_to_code[file] = row['code_name']
                    break

        qdescp_files = []
        if not hasattr(self, '_source_code_names'):
            self._source_code_names = {}
        for row in input_rows:
            code_name = row['code_name']
            existing = generated_by_code.get(code_name, [])
            if existing:
                qdescp_files.extend(existing)
                for file in existing:
                    self._source_code_names[str(Path(file).resolve())] = code_name
                continue
            source_files = generation_key_to_files.get(row['generation_key'], [])
            if not source_files:
                self.args.log.write(
                    f"\nx  WARNING! CSEARCH produced no usable conformers for {code_name}; "
                    "this row will be excluded from the descriptor CSVs."
                )
            for source_file in source_files:
                alias_file = self._qdescp_alias_path(
                    destination_csearch,
                    source_file,
                    file_to_code.get(source_file),
                    code_name,
                )
                self._write_qdescp_alias_sdf(source_file, alias_file, row['metadata'])
                qdescp_files.append(str(alias_file))
                self._source_code_names[str(alias_file.resolve())] = code_name
        return qdescp_files
    

    def get_boltz_n_save_csv(self, destination, qdescp_files, descp_dict, boltz_dir, smarts_targets):
        """Process molecular properties and generate Boltzmann-averaged data files.
        
        This method:
        1. Processes each valid input file to extract molecular properties
        2. Generates Boltzmann-weighted JSON files for each molecule
        3. Creates final CSV files with combined data
        
        Args:
            destination (Path): Output directory path
            qdescp_files (list): List of input structure files
            descp_dict (dict): Dictionary of descriptors to calculate
            boltz_dir (Path): Directory for Boltzmann-weighted results
            smarts_targets (list): SMARTS patterns for atom matching
        """
        self.args.log.write('\no  Running RDKit and collecting molecular properties (for all inputs)')
        all_prefixes_atoms = []
        averaged_names = set()
        
        for _, file in enumerate(qdescp_files):
            if file in self.args.invalid_calcs and not self._find_conformer_jsons(
                destination, self._get_molecule_name(file)
            ):
                continue
                
            # Process each valid molecule
            descp_dict_indiv = descp_dict.copy()
            descriptor_sdf = self._descriptor_sdf_by_source.get(file, file)
            mols = load_sdf(descriptor_sdf)
            mol = mols[0]
            
            # Get molecule name from CSV or file
            name = self._get_molecule_name(file)
            if name in averaged_names:
                continue
            
            # Find and process JSON files for each conformer
            json_files = self._find_conformer_jsons(destination, name)
            if json_files:
                _ = self.get_boltz_props(
                    json_files, name, boltz_dir, "xtb", 
                    descp_dict_indiv, smarts_targets, mol, all_prefixes_atoms
                )
                averaged_names.add(name)
            
        # Create final CSV files
        _ = self.write_csv_boltz_data(destination)
        
    def _get_molecule_name(self, file):
        """Extract molecule name from CSV if available, otherwise from filename.
        
        Args:
            file (str): Path to input file
            
        Returns:
            str: Molecule name/identifier
        """
        source_key = str(Path(file).resolve())
        if source_key in getattr(self, '_source_code_names', {}):
            return self._source_code_names[source_key]
        if self.args.csv_name and os.path.exists(self.args.csv_name):
            df_qdescp = self._read_input_csv()
            file_base = os.path.basename(file)
            
            code_names = df_qdescp['code_name'].astype(str).tolist()
            for code_name in sorted(code_names, key=len, reverse=True):
                if Path(file).stem == code_name or file_base.startswith(f"{code_name}_"):
                    return code_name
                    
        return Path(file).stem
        
    def _find_conformer_jsons(self, destination, name):
        """Find this run's successful conformer JSON files for a molecule.
        
        Args:
            destination (Path): Directory containing JSON files
            name (str): Base name of the molecule
            
        Returns:
            list: Paths to conformer JSON files
        """
        # Never discover results by prefix: similarly named molecules and old
        # conformers may share that prefix in a reused destination directory.
        return sorted(getattr(self, '_conformer_results', {}).get(name, []))


    def get_boltz_props(self, json_files, name, boltz_dir, calc_type, descp_dict_indiv, smarts_targets, mol, all_prefixes_atoms):
        """Calculate Boltzmann-weighted properties from conformer results.
        
        This method:
        1. Reads properties from JSON files
        2. Calculates Boltzmann weights based on energies
        3. Averages properties across conformers
        4. Adds RDKit molecular descriptors
        5. Saves results to new JSON file
        
        Args:
            json_files (list): List of JSON files with conformer data
            name (str): Base name for output files
            boltz_dir (Path): Output directory for Boltzmann results
            calc_type (str): Calculation type ('xtb' or 'nmr')
            descp_dict_indiv (dict): Property dictionary for this molecule
            smarts_targets (list): SMARTS patterns to match
            mol: RDKit molecule object for descriptor calculation
            all_prefixes_atoms (list): List of atomic property prefixes
            
        Returns:
            None: Results are saved to JSON file
        """
        # Ensure smarts_targets is a list even if None
        if smarts_targets is None:
            smarts_targets = []

        full_json_data = {}

        energy, records = [], []
        for json_file in json_files:
            json_data = read_json(json_file)
            records.append(json_data)
            energy.append(json_data.get("total energy") if calc_type.lower() == "xtb" else json_data["optimization"]["scf"]["scf energies"][-1])

        states = set()
        if calc_type.lower() == 'xtb':
            for record, value in zip(records, energy):
                try:
                    if np.isfinite(float(value)) and 'charge' in record and 'mult' in record:
                        states.add(resolve_charge_mult(record['charge'], record['mult']))
                except (TypeError, ValueError):
                    continue
            if len(states) > 1:
                self.args.log.write(f"\nx  No Boltzmann average for {name}: conformers have different charges/multiplicities. Use separate input files for each electronic state.")
                self.success = False
                return
            if states:
                full_json_data['charge'], full_json_data['mult'] = next(iter(states))

        try:
            weights = get_boltz(energy)
        except ValueError as exc:
            self.args.log.write(f"\nx  No Boltzmann average for {name}: {exc}")
            return
        populated = [(file, value, data) for file, value, data, weight in zip(json_files, energy, records, weights) if weight > 0]
        if not populated:
            return
        json_files = [file for file, _, _ in populated]
        energy = [value for _, value, _ in populated]
        records = [data for _, _, data in populated]
        json_data = records[-1]

        # include the prefixes for names of atomic properties
        if len(json_data['prefixes_atom_prop']) > 0:
            all_prefixes_atoms = all_prefixes_atoms + json_data['prefixes_atom_prop']
            descp_dict_indiv['atom_props'],descp_dict_indiv['interpret_atoms'],descp_dict_indiv['denovo_atoms'] = assign_prefix_atom_props(json_data['prefixes_atom_prop'],descp_dict_indiv['atom_props'],descp_dict_indiv['interpret_atoms'],descp_dict_indiv['denovo_atoms'])

        # get all the properties (full level)
        full_json_data = full_level_boltz(descp_dict_indiv,json_files,energy,smarts_targets,full_json_data, conformer_data=records)

        # Calculate RDKit descriptors if molecule is provided
        if mol is not None:
            # Calculate all RDKit properties for full_json_data
            full_json_data = get_rdkit_properties(self,full_json_data, mol)

        _ = convert_ndarrays(full_json_data)

        # Save the averaged properties to a file
        boltz_file = Path(boltz_dir) / f"{name}_boltz.json"
        _ = dict_to_json(self, str(boltz_file), full_json_data)
        if not hasattr(self, '_boltz_code_names'):
            self._boltz_code_names = {}
        self._boltz_code_names[str(boltz_file.resolve())] = name


    def qdescp_set_up(self):
        """Initialize and validate QDESCP run settings.
        
        This method performs initial setup and validation:
        1. Sets default program to xTB if not specified
        2. Validates program selection (xTB or NMR)
        3. Configures parallel processing settings
        4. Sets sampling parameters
        5. Validates input files and directories
        6. Creates required output directories
        
        Returns:
            tuple: Contains:
                - self: Updated QDESCP instance
                - destination (Path): Configured output directory
                - smarts_targets (list): SMARTS patterns to match
                - boltz_dir (Path): Directory for Boltzmann calculations
  
        Raises:
            SystemExit: If program selection or input files are invalid
        """
        try:
            self.args = normalize_qdescp_runtime_options(self.args)
        except ValueError as exc:
            self._error_exit(str(exc))

        # Processing configuration
        if self.args.nprocs is None:
            self.args.nprocs = 8

        if self.args.auto_sample == 'auto':
            self.args.auto_sample = 'low'

        # Validate input parameters
        self._validate_inputs()
        
        # Process input files if provided
        if self.args.files and not self.args.input:
            check_files(self, 'qdescp')
            self.args.files = self.get_unique_files()
            
        # Copy SMARTS patterns for atomic descriptors
        smarts_targets = self.args.qdescp_atoms.copy()

        destination = set_destination(self,'QDESCP')

        # print version of xTB
        destination.mkdir(exist_ok=True, parents=True)

        # create folder to store Boltzmann weighted properties
        boltz_dir = Path(f"{destination}/boltz")
        if os.path.exists(f"{boltz_dir}"):
            self.args.log.write(f'\nx  A previous folder of {boltz_dir} already existed, it was removed and replaced with the results of this QDESCP run.')
            shutil.rmtree(f"{boltz_dir}")
        boltz_dir.mkdir(exist_ok=True, parents=True)

        return self,destination,smarts_targets,boltz_dir


    def write_csv_boltz_data(self, destination):
        """Generate CSV files containing Boltzmann-averaged descriptor data.
        
        This method combines descriptor data from JSON files with input CSV data
        and generates multiple output files:
        - Full descriptor database
        - De novo descriptor subset
        - Interpretable descriptor subset
        
        The method handles both AQME-Descriptors and AQME-ROBERT workflows.
        
        Args:
            destination (Path): Directory containing Boltzmann JSON files
        """
        temp_csv = Path(os.getcwd()).joinpath("AQME_run.csv")
        code_names = self._get_code_names(temp_csv)
        
        # Process JSON files
        boltz_data = self._process_boltz_json_files(destination, code_names)
        if boltz_data is None or boltz_data.empty:
            self.args.log.write("x  No descriptors were generated with QDESCP, please check the WARNINGS above.")
            return
            
        # Generate output files
        name_db = 'ROBERT' if self.args.robert and os.path.exists(self.args.csv_name) else 'Descriptors'
        self._generate_output_files(destination, boltz_data, name_db, temp_csv)
        
    def _get_code_names(self, temp_csv):
        """Extract or generate code names for molecules.
        
        Args:
            temp_csv (Path): Path for temporary CSV file
            
        Returns:
            list: List of code names
        """
        if self.args.csv_name and os.path.exists(self.args.csv_name):
            return fix_cols_names(pd.read_csv(self.args.csv_name))["code_name"].astype(str).tolist()
            
        # Generate code names from file names
        code_names = [Path(file).stem for file in self.args.files]
        normalized_names = self._normalize_code_names(code_names)
        
        # Create temporary CSV
        df = pd.DataFrame({
            'code_name': normalized_names,
            'SMILES': [np.nan] * len(code_names)
        })
        df.to_csv(temp_csv, index=False)
        self.args.csv_name = str(temp_csv)
        
        return code_names
        
    def _normalize_code_names(self, code_names):
        """Preserve opaque identifiers, including numeric and backend-like suffixes.
        
        Args:
            code_names (list): Original code names
            
        Returns:
            list: Normalized code names
        """
        return [str(name) for name in code_names]
                   
    def _process_boltz_json_files(self, destination, code_names):
        """Process Boltzmann-weighted JSON files into DataFrame.
        
        Args:
            destination (Path): Directory containing JSON files
            code_names (list): List of molecule code names
            
        Returns:
            DataFrame: Combined data from all JSON files
        """
        if hasattr(self, '_boltz_code_names'):
            boltz_json_files = sorted(self._boltz_code_names)
        else:
            boltz_json_files = sorted(Path(destination).joinpath('boltz').glob('*_boltz.json'))
        
        dfs = []
        for file in boltz_json_files:
            name_indiv = self._map_json_to_code_name(file, code_names)
            if name_indiv is None:
                continue
            data = pd.read_json(file, lines=True)
            # Electronic-state metadata belongs in JSON; CSV input columns
            # retain their names and are updated for explicit overrides below.
            data = data.drop(columns=['charge','mult'], errors='ignore')
            data.insert(loc=0, column='code_name', value=name_indiv)
            dfs.append(data)
            
        return pd.concat(dfs, ignore_index=True) if dfs else None
        
    def _map_json_to_code_name(self, json_file, code_names):
        """Map JSON filename to original code name.
        
        Args:
            json_file (str): Path to JSON file
            code_names (list): List of original code names
            
        Returns:
            str: Mapped code name
        """
        json_path = str(Path(json_file).resolve())
        code_name = getattr(self, '_boltz_code_names', {}).get(
            json_path, Path(json_file).name.removesuffix('_boltz.json')
        )
        return code_name if code_name in code_names else None
        
    def _generate_output_files(self, destination, df_full, name_db, temp_csv):
        """Generate final CSV output files.
        
        Args:
            destination (Path): Output directory
            df_full (DataFrame): Combined descriptor data
            name_db (str): Database name (ROBERT or Descriptors)
            temp_csv (Path): Path to temporary CSV
        """
        if not os.path.exists(self.args.csv_name):
            self.args.log.write(
                f"\nx  The input csv_name provided ({self.args.csv_name}) does not exist. "
                f"A combined database for AQME-{name_db} workflows will not be created "
                "(but you can still check the raw descriptors in the QDESCP folder)."
            )
            return
            
        combined_df = self._prepare_combined_dataframe(df_full)
        if combined_df is None:
            return
            
        self._save_descriptor_files(destination, combined_df, name_db)
        _ = self.process_aqme_csv(name_db)
        os.remove(temp_csv) if os.path.exists(temp_csv) else None
        
    def _prepare_combined_dataframe(self, df_full):
        """Prepare combined DataFrame with input and descriptor data.
        
        Args:
            df_full (DataFrame): Descriptor data
            
        Returns:
            DataFrame: Combined data, or None if invalid
        """
        input_df = pd.read_csv(self.args.csv_name)
        input_df = fix_cols_names(input_df)
        for key in ('charge', 'mult'):
            if key in input_df and getattr(self.args, key, None) is not None:
                input_df[key] = getattr(self.args, key)

        if 'code_name' not in input_df.columns:
            self.args.log.write(
                f"\nx  The input csv_name provided ({self.args.csv_name}) does not contain "
                "the code_name column. A combined database for AQME-{name_db} workflows "
                "will not be created."
            )
            return None
            
        if 'SMILES' not in input_df.columns:
            return None

        # Any column beyond code_name/SMILES (e.g. a target/y column) is kept
        # in every output level, not just "full"
        self._input_extra_cols = [
            c for c in input_df.columns if c not in ('code_name', 'SMILES')
        ]

        df_full = df_full.copy()
        df_full["code_name"] = df_full["code_name"].astype(str)
        input_df["code_name"] = input_df["code_name"].astype(str)

        missing = input_df.loc[~input_df['code_name'].isin(df_full['code_name']), 'code_name'].tolist()
        if missing:
            self.args.log.write(
                f"\nx  WARNING! Excluding rows without successful descriptor results: {', '.join(missing)}."
            )
        
        return input_df.merge(
            df_full,
            on="code_name",
            how="inner",
            validate="many_to_one",
        )
        
    def _save_descriptor_files(self, destination, combined_df, name_db):
        """Save descriptor data to various output files.
        
        Args:
            destination (Path): Output directory
            combined_df (DataFrame): Combined descriptor data
            name_db (str): Database name
        """
        csv_basename = os.path.basename(self.args.csv_name)
        paths = self._setup_output_paths(name_db, csv_basename)
        
        # Save raw data if no specific atoms were selected
        if len(self.args.qdescp_atoms) == 0:
            self._save_raw_data(destination, combined_df, paths)
            
        # Save clean data (without list columns)
        clean_df = combined_df.drop(columns=[
            col for col in combined_df.columns 
            if combined_df[col].apply(lambda x: isinstance(x, list)).any()
        ])
        
        self._save_clean_data(clean_df, paths)
        self._log_success(name_db, csv_basename)
        
    def _setup_output_paths(self, name_db, csv_basename):
        """Set up paths for output files.
        
        Args:
            name_db (str): Database name
            csv_basename (str): Base name for CSV files
            
        Returns:
            dict: Dictionary of output paths
        """
        output_dir = self._get_output_dir()
        paths = {
            'full': output_dir.joinpath(f'AQME-{name_db}_full_{csv_basename}'),
            'denovo': output_dir.joinpath(f'AQME-{name_db}_denovo_{csv_basename}'),
            'interpret': output_dir.joinpath(f'AQME-{name_db}_interpret_{csv_basename}')
        }
        
        # Remove existing files
        for path in paths.values():
            if os.path.exists(path):
                os.remove(path)
                
        return paths
        
    def _save_raw_data(self, destination, combined_df, paths):
        """Save raw data including atomic descriptors.
        
        Args:
            destination (Path): Output directory
            combined_df (DataFrame): Combined data
            paths (dict): Output file paths
        """
        dat_dir = Path(destination.joinpath('raw_data'))
        dat_dir.mkdir(exist_ok=True, parents=True)
        
        # Save full data
        combined_df.to_csv(
            Path(dat_dir).joinpath(os.path.basename(paths['full'])),
            index=None, header=True, float_format=QDESCP_CSV_FLOAT_FORMAT
        )
        
        # Save descriptor subsets
        for level in ['denovo', 'interpret']:
            descriptors = find_level_names(combined_df, level, extra_cols=getattr(self, '_input_extra_cols', None))
            subset_df = combined_df[descriptors]
            subset_df.to_csv(
                Path(dat_dir).joinpath(os.path.basename(paths[level])),
                index=None, header=True, float_format=QDESCP_CSV_FLOAT_FORMAT
            )
            
    def _save_clean_data(self, clean_df, paths):
        """Save clean data without list columns.
        
        Args:
            clean_df (DataFrame): Cleaned data
            paths (dict): Output file paths
        """
        clean_df.to_csv(
            paths['full'], index=None, header=True, float_format=QDESCP_CSV_FLOAT_FORMAT
        )

        for level in ['denovo', 'interpret']:
            descriptors = find_level_names(clean_df, level, extra_cols=getattr(self, '_input_extra_cols', None))
            subset_df = clean_df[descriptors]
            subset_df.to_csv(
                paths[level], index=None, header=True, float_format=QDESCP_CSV_FLOAT_FORMAT
            )
            
    def _log_success(self, name_db, csv_basename):
        """Log successful file creation.
        
        Args:
            name_db (str): Database name
            csv_basename (str): Base name of CSV files
        """
        self.args.log.write(
            f"o  The AQME-{name_db}_full_{csv_basename}, "
            f"AQME-{name_db}_denovo_{csv_basename} and "
            f"AQME-{name_db}_interpret_{csv_basename} databases "
            f"were created in {self._get_output_dir()}"
        )

    def _get_output_dir(self):
        """Folder of the AQME-ROBERT/Descriptors CSVs (the initial folder by
        default, or QDESCP/<name> for each column of a multi-SMILES CSV)."""
        output_dir = getattr(self, '_qdescp_output_dir', None)
        return Path(output_dir) if output_dir is not None else Path(self.args.initial_dir)

    def gather_files_and_run(self, destination, file, atom_props, smarts_targets, bar):
        """Process input file(s) through xTB calculation and property collection.
        
        This method handles the complete process for a single input file:
        1. Converts input files to XYZ format if needed
        2. Extracts charge and multiplicity information
        3. Runs xTB calculations for each conformer
        4. Collects and processes properties
        5. Generates JSON output files
        
        Args:
            destination (Path): Output directory path
            file (str): Input file path (XYZ/PDB/SDF format)
            atom_props (list): Atomic properties to collect
            smarts_targets (list): SMARTS patterns to match
            bar (IncrementalBar): Progress bar instance
            
        Note:
            - For XYZ files, conformers are processed directly
            - Other formats are converted to XYZ using OpenBabel
            - Charge/multiplicity are read from files or use defaults
            - Progress is tracked via the progress bar
        """
        # Get base name and extension
        name = '.'.join(os.path.basename(Path(file)).split('.')[:-1])
        ext = os.path.basename(Path(file)).split(".")[-1]
        self.args.log.write(f"\n\n   ----- {name} -----")
        
        # Get conformers and their properties
        xyz_files, xyz_charges, xyz_mults = self._get_conformer_data(file, name, ext)

        # Process each conformer
        for xyz_file, charge, mult in zip(xyz_files, xyz_charges, xyz_mults):
            name_xtb = '.'.join(os.path.basename(Path(xyz_file)).split(".")[:-1])
          
            if self._process_single_conformer(
                destination, file, xyz_file, charge, mult, name_xtb, 
                atom_props, smarts_targets
            ) is False:
                self.success = False
            
        bar.next()
        
    def _get_conformer_data(self, file, name, ext):
        """Extract conformer geometries and properties.
        
        Args:
            file (str): Input file path
            name (str): Base name without extension 
            ext (str): File extension
            
        Returns:
            tuple: Lists of (xyz files, charges, multiplicities)
        """
        xyz_files, xyz_charges, xyz_mults = [], [], []
        
        if ext.lower() == "sdf":
            if not hasattr(self, 'property_calc'):
                self.property_calc = PropertyCalculator(self.args)
            mols = load_sdf(file)
            reference = mols[0]
            for index, mol in enumerate(mols, start=1):
                if mol is None:
                    raise ValueError(f"Invalid conformer {index} in {file}")
                mol = align_conformer_atoms(reference, mol)
                conf_name = f"{name}_conf_{index}"
                xyz = Path(file).resolve().parent / f"{conf_name}.xyz"
                charge, mult = resolve_charge_mult(self.args.charge, self.args.mult, mol)
                write_xyz_with_state(mol, xyz, charge, mult)
                self.property_calc._templates_by_name[(str(Path(file).resolve()), conf_name)] = mol
                xyz_files.append(str(xyz))
                xyz_charges.append(charge)
                xyz_mults.append(mult)
        elif ext.lower() == "xyz":
            xyzall_2_xyz(file, name)
            xyz_files, xyz_charges, xyz_mults = self._process_xyz_conformers(file, name)
        else:
            self._convert_to_xyz(file, name, ext)
            xyz_files, xyz_charges, xyz_mults = self._process_other_conformers(file, name)
            
        return xyz_files, xyz_charges, xyz_mults
        
    def _list_conformer_xyz_files(self, file, name):
        """List the conformer XYZ files of an input, sorted by conformer index.
        
        The files are written by OpenBabel with the -m option, which names them
        {name}_conf_1.xyz, {name}_conf_2.xyz, etc. glob() returns them in an
        arbitrary order, so they are sorted by their numeric conformer index to
        keep them aligned with the conformer order of the original file (i.e.
        with the charges and multiplicities read from an SDF).
        
        Args:
            file (str): Input file path
            name (str): Base name without extension
            
        Returns:
            list: Absolute paths of the conformer XYZ files, sorted by index
        """
        xyz_files_list = [
            os.path.abspath(x)
            for x in glob.glob(f"{os.path.dirname(Path(file))}/*.xyz")
            if os.path.basename(x).startswith(f'{name}_conf_')
        ]
        
        return sorted(xyz_files_list, key=lambda x: extract_conf_index(Path(x).stem))
        
    def _process_xyz_conformers(self, file, name):
        """Process conformers from XYZ input.
        
        Args:
            file (str): Input XYZ file
            name (str): Base name for outputs
            
        Returns:
            tuple: Lists of (xyz files, charges, multiplicities)
        """
        xyz_files, xyz_charges, xyz_mults = [], [], []
        xyz_files_list = self._list_conformer_xyz_files(file, name)
        
        for conf_file in xyz_files_list:
            charge = (self.args.charge if self.args.charge is not None 
                     else read_xyz_charge_mult(conf_file)[0])
            mult = (self.args.mult if self.args.mult is not None 
                   else read_xyz_charge_mult(conf_file)[1])
                   
            xyz_files.append(conf_file)
            xyz_charges.append(charge)
            xyz_mults.append(mult)
            
        return xyz_files, xyz_charges, xyz_mults
        
    def _process_other_conformers(self, file, name):
        """Process conformers from non-XYZ input.
        
        Args:
            file (str): Input file path
            name (str): Base name for outputs
            
        Returns:
            tuple: Lists of (xyz files, charges, multiplicities)
        """
        xyz_files, xyz_charges, xyz_mults = [], [], []
        xyz_files_list = self._list_conformer_xyz_files(file, name)
        
        # Get charges and multiplicities
        metadata = None
        if self.args.charge is None or self.args.mult is None:
            metadata = mol_from_sdf_or_mol_or_mol2(file, "csearch", self.args)
        charges = ([self.args.charge] * len(xyz_files_list) if self.args.charge is not None
                  else metadata[1])
                  
        mults = ([self.args.mult] * len(xyz_files_list) if self.args.mult is not None
                 else metadata[2])
        
        # Collect conformer data
        for i, conf_file in enumerate(xyz_files_list):
            xyz_files.append(conf_file)
            xyz_charges.append(charges[i])
            xyz_mults.append(mults[i])
            
        return xyz_files, xyz_charges, xyz_mults
        
    def _process_single_conformer(self, destination, file, xyz_file, charge, mult,
                                name_xtb, atom_props, smarts_targets, prepared_properties=None):
        """Process a single conformer through xTB and property collection.
        
        Args:
            destination (Path): Output directory
            file (str): Original input file
            xyz_file (str): Conformer XYZ file
            charge (int): Molecular charge
            mult (int): Multiplicity 
            name_xtb (str): Base name for outputs
            atom_props (list): Properties to collect
            smarts_targets (list): SMARTS patterns
        """
        self.args.log.write(f"\no  Running xTB and collecting properties ({name_xtb})")

        path_name = Path(os.path.dirname(file)).joinpath(
            '.'.join(os.path.basename(Path(file)).split(".")[:-1])
        )
        
        if prepared_properties is None:
            prepared_properties = self.run_opt_xtb(file, xyz_file, charge, mult, name_xtb, destination)
        xtb_passing, xtb_files_props = prepared_properties
        
        path_name = Path(os.path.dirname(file)).joinpath(
            '.'.join(os.path.basename(Path(file)).split(".")[:-1])
        )

        if xtb_passing:
            descriptor_sdf = self._select_descriptor_sdf(
                file, xtb_files_props
            )
            # Per-conformer matching uses the private structure below. The
            # molecule-level Boltzmann stage runs after cleanup, so retain a
            # persistent ensemble path for its RDKit molecular descriptors.
            self._descriptor_sdf_by_source[file] = xtb_files_props.get('sdf_filtered') or file
            xtb_passing = self.morfeus_properties(
                path_name, atom_props, smarts_targets,
                xtb_files_props, charge, mult, file,
                descriptor_sdf=descriptor_sdf
            )

        self.cleanup(name_xtb, destination, xtb_passing, xtb_files_props)
        if xtb_passing:
            source_key = str(Path(file).resolve())
            owner = self._conformer_owner_by_source[source_key]
            result_path = str((Path(destination) / f"{name_xtb}.json").resolve())
            self._conformer_results[owner].append(result_path)
        return bool(xtb_passing)

    def _select_descriptor_sdf(self, source_sdf, xtb_files_props):
        """Select the authoritative SDF for atom descriptor assignment.

        CSEARCH/explicit input SDFs are used when QDESCP is instructed not to
        optimize.  When QDESCP performs its internal CMIN step, the SDF
        written by that step is used instead, because it contains the final
        atom order and coordinates used by the descriptor calculation.
        """
        descriptor = xtb_files_props.get('sdf_descriptor')
        if descriptor and os.path.exists(descriptor):
            return descriptor
        cmin_sdf = xtb_files_props.get('sdf_filtered')
        if cmin_sdf and os.path.exists(cmin_sdf):
            return cmin_sdf

        return source_sdf


    def run_opt_xtb(self, file, xyz_file, charge, mult, name, destination):
        """Run xTB property calculations for a molecule.

        Args:
            file (str): Original input file path
            xyz_file (str): XYZ format geometry file path
            charge (int): Molecular charge
            mult (int): Molecular multiplicity
            name (str): Base name for output files
            destination (Path): Output directory path
            
        Returns:
            tuple: (success status, dict of file paths)
        """
        success, files = self.property_calc.calculate_properties(
            xyz_file, charge, mult, name, destination, source_sdf=file
        )
        
        if not success and file not in self.args.invalid_calcs:
            self.args.invalid_calcs.append(file)
            self.args.log.write(
                f"x  WARNING! {file} did not finish correctly and no descriptors "
                "will be generated for this system. Common causes: incorrect "
                "CHARGE and/or MULTIPLICITY (adjust with --charge/--mult options)."
            )
            
        return success, files


    def morfeus_properties(
        self,
        name_initial,
        atom_props,
        smarts_targets,
        xtb_files_props,
        charge,
        mult,
        file,
        descriptor_sdf=None,
    ):
        """Calculate and collect MORFEUS molecular descriptors.
        
        This method:
        1. Reads molecular geometry from XYZ file
        2. Calculates MORFEUS descriptors
        3. Assigns atomic properties based on SMARTS patterns
        4. Saves results to JSON file
        
        Args:
            name_initial (str): Base name for input/output files
            atom_props (list): Atomic properties to calculate
            smarts_targets (list): SMARTS patterns for atom matching
            xtb_files_props (dict): Dictionary of file paths 
            charge (int): Molecular charge
            mult (int): Molecular multiplicity
            file (str): Original input file path
            
        Returns:
            bool: Whether descriptors were successfully saved to JSON
            
        Raises:
            FileNotFoundError: If XYZ file is missing
            Exception: If MORFEUS descriptor calculation fails
        """

        # load initial json and add coordinates
        json_data = {}

        xyz_path = Path(xtb_files_props['xyz']).resolve()
        json_path = Path(xtb_files_props['json']).resolve()

        try:
            with open(xyz_path, "r", encoding='utf-8') as f:
                inputs = f.readlines()
        except FileNotFoundError:
            self.args.log.write(f"x  ERROR! The xyz file for {name_initial} was not found. No descriptors will be generated for this system.")
            if file not in self.args.invalid_calcs:
                self.args.invalid_calcs.append(file)
            return False

        # add MORFEUS properties to JSON
        try:
            n_atoms = int(inputs[0].strip())
            rows = [line.split() for line in inputs[2:2 + n_atoms]]
            if n_atoms < 1 or len(rows) != n_atoms or any(len(row) != 4 for row in rows):
                raise ValueError("Incomplete XYZ geometry")
            coordinates = [row[1:] for row in rows]
            if not np.isfinite(np.asarray(coordinates, dtype=float)).all():
                raise ValueError("Non-finite XYZ coordinates")
            json_data["coordinates"] = coordinates
            json_data['charge'], json_data['mult'] = resolve_charge_mult(charge, mult)
            global_properties_morfeus = calculate_morfeus_descriptors(
                str(xyz_path),
                self,
                charge,
                mult,
                smarts_targets,
                name_initial,
                structure_file=descriptor_sdf,
            )
            if not np.isfinite(float(global_properties_morfeus.get("total energy"))):
                raise ValueError("MORFEUS did not return a finite total energy")
            json_data.update(global_properties_morfeus)

            json_data = self.assign_atomic_properties(
                json_data, name_initial, atom_props, smarts_targets,
                structure_file=descriptor_sdf,
            )
            json_path.parent.mkdir(parents=True, exist_ok=True)
            with json_path.open("w", encoding="utf-8") as outfile:
                json.dump(json_data, outfile)
        except Exception as e:
            self.args.log.write(f"x  ERROR! Failed to calculate MORFEUS descriptors for {name_initial}: {e}\n")
            if file not in self.args.invalid_calcs:
                self.args.invalid_calcs.append(file)
            return False
        return True


    def assign_atomic_properties(
        self,
        json_data,
        name_initial,
        atom_props,
        smarts_targets,
        structure_file=None,
    ):
        """Assign atomic properties based on SMARTS pattern matches.
        
        This method:
        1. Matches SMARTS patterns to atoms
        2. Assigns property prefixes to matched atoms
        3. Updates JSON data with atomic properties
        
        Args:
            json_data (dict): Dictionary of molecular data
            name_initial (str): Base name for molecule
            atom_props (list): Atomic properties to assign
            smarts_targets (list): SMARTS patterns to match
            
        Returns:
            dict: Updated JSON data with atomic properties
            
        Note:
            - Property prefixes are tracked to avoid duplicates
            - Properties are assigned only to matched atoms
            - Pattern matches use RDKit SMARTS matcher
        """

        prefixes_atom_prop = []
        
        pattern_dict = get_matches_idx_n_prefix(
            self,
            smarts_targets,
            name_initial,
            structure_file=structure_file,
        )
        if len(pattern_dict.keys()) > 0:
            for pattern in pattern_dict:
                # Assign atomic descriptors to each identified atom and update database for final JSON file
                prefixes_atom_prop, json_data = update_atom_props_json(pattern_dict[pattern]['sorted_indices'],
                                                    pattern_dict[pattern]['match_names'],
                                                    atom_props,json_data,prefixes_atom_prop,pattern,
                                                    pattern_dict[pattern]['n_types'])

        # updates the prefixes used for atomic props
        json_data['prefixes_atom_prop'] = prefixes_atom_prop

        return json_data
    

    def cleanup(self, name, destination, xtb_passing, xtb_files_props):
        """Clean up calculation files and organize results.
        
        This method:
        1. Moves successful calculation results to destination
        2. Moves failed calculations to failed/ subdirectory
        3. Cleans up temporary files and directories
        
        Args:
            name (str): Base name for files
            destination (Path): Output directory path
            xtb_passing (bool): Whether xTB calculation succeeded
            xtb_files_props (dict): Dictionary of file paths
            
        Note:
            - Successful calculations: JSON and XYZ files preserved
            - Failed calculations: All files moved to failed/ directory
            - Temporary directories are removed
        """

        if xtb_passing: # only move molecules with successful xTB calcs
            # save JSON and XYZ files
            final_json = f"{destination}/{name}.json"
            shutil.move(xtb_files_props['json'], final_json)
            final_xyz = f"{destination}/{name}.xyz"
            shutil.move(xtb_files_props['xyz'], final_xyz)

            # delete xTB raw data
            shutil.rmtree(f"{destination}/{name}")

        else:
            if not os.path.exists(f"{destination}/failed"): 
                Path(f"{destination}/failed").mkdir()
            if os.path.exists(f"{destination}/failed/{name}"): 
                self.args.log.write(f'\nx  A previous folder of {name} already existed in failed, it was removed and replaced with the results of this QDESCP run.')
                shutil.rmtree(f"{destination}/failed/{name}")
            shutil.move(f"{destination}/{name}", f"{destination}/failed/{name}")


    def get_unique_files(self):
        """Filter input files to remove duplicates based on SMILES.

        This method:
        1. Reads the SMILES string of each input file (when present)
        2. Identifies duplicate structures among the files that carry a SMILES
        3. Keeps only unique structures

        Returns:
            list: Paths to unique input files

        Note:
            - Duplicates are identified by exact SMILES match
            - Files without a SMILES property (e.g. xyz/json inputs, or sdf
              files not generated from a QDESCP CSV run) are always kept:
              SMILES-based duplicate detection simply does not apply to them
            - Warning is logged for duplicate structures
        """
        unique_files = []
        seen = {}

        for file in self.args.files:
            smi = get_sdf_property(file, "SMILES")
            smi = smi.split()[0] if smi else None

            if smi is None:
                unique_files.append(file)
                continue

            try:
                states = tuple(sorted({resolve_charge_mult(getattr(self.args, 'charge', None),
                                                          getattr(self.args, 'mult', None), value)
                                       for value in load_sdf(file) if value is not None}))
            except (OSError, ValueError):
                states = (str(file),)  # Unknown states must never cause a row to be discarded.
            key = (smi, states)
            if key not in seen:
                seen[key] = file
                unique_files.append(file)
            else:
                self.args.log.write(f'x  WARNING! "{os.path.basename(file)}" will not be calculated since it has the same SMILES and electronic state as "{os.path.basename(seen[key])}"')

        return unique_files
        
    def _error_exit(self, message):
        """Log error message and exit the program.
        
        Args:
            message (str): Error message to log before exiting
        """
        self.args.log.write(f"\nx  {message}")
        self.args.log.finalize()
        sys.exit(1)
        
    def _validate_inputs(self):
        """Validate input parameters for QDESCP calculation.
        
        This method checks:
        - CSV file existence
        - Solvent compatibility
        - Input file validity
        
        Raises:
            SystemExit: If validation fails
        """
        # Check CSV file existence
        if self.args.csv_name is not None:
            csv_path = Path(self.args.csv_name)
            if not csv_path.exists():
                self._error_exit(
                    f"CSV file {csv_path} not found. Please verify the path."
                )
                
        # Check solvent compatibility. A solvent can be requested with
        # --qdescp_solvent or with xTB solvation keywords (i.e. --alpb, --gbsa),
        # and both must stop the run instead of being silently ignored
        solvent_options = []
        if self.args.qdescp_solvent is not None:
            solvent_options.append("--qdescp_solvent")
        keywords = getattr(self.args, "xtb_keywords", None) or ""
        solvent_options += [
            keyword for keyword in str(keywords).split()
            if keyword.lower() in SOLVENT_KEYWORDS
        ]

        if solvent_options:
            self._error_exit(
                f"The current version of AQME does not support solvation in QDESCP "
                f"(found {', '.join(solvent_options)})! Descriptors are calculated with "
                "PTB, which does not include implicit solvation models. Please remove "
                "these options and run QDESCP in gas phase."
            )
        
    def _convert_to_xyz(self, file, name, ext):
        """Convert input file to XYZ format using OpenBabel.
        
        Args:
            file (str): Input file path
            name (str): Base name for output files
            ext (str): Input file extension
        """
        command_pdb = [
            "obabel",
            f"-i{ext.lower()}",
            file,
            "-oxyz", 
            f"-O{os.path.dirname(os.path.abspath(file))}/{name}_conf_.xyz",
            "-m"
        ]
        subprocess.run(
            command_pdb,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, check=True)
    
    def process_aqme_csv(self, name_db):
        """Keep successful descriptor rows in input order without imputing results.

        Duplicate generation results are assigned explicitly to their source rows
        before averaging. A missing row is a failed calculation, so it must not
        be reintroduced or filled from another molecule with the same SMILES.
        """
        input_df = fix_cols_names(self._read_input_csv())
        order = {str(code): index for index, code in enumerate(input_df['code_name'])}
        for suffix in ['full', 'denovo', 'interpret']:
            csv_file = self._get_output_dir() / f'AQME-{name_db}_{suffix}_{Path(self.args.csv_name).name}'
            try:
                data = fix_cols_names(pd.read_csv(csv_file))
            except FileNotFoundError:
                self.args.log.write(f"Not found {csv_file}. Please check if the file was generated correctly.")
                continue
            data['code_name'] = data['code_name'].astype(str)
            data = data.sort_values('code_name', key=lambda values: values.map(order), kind='stable')
            data.to_csv(csv_file, index=False, float_format=QDESCP_CSV_FLOAT_FORMAT)


    def qdescp_nmr_workflow(self, boltz_dir):
        """Run NMR workflow for chemical shift prediction.
        
        This method:
        1. Validates input files (must be JSON format)
        2. Processes conformer JSON files
        3. Calculates Boltzmann-weighted NMR properties
        4. Applies empirical corrections if provided
        
        Args:
            boltz_dir (Path): Directory for Boltzmann-averaged results
            
        Raises:
            SystemExit: If input files are not in JSON format
        """
        
        self.args.log.write(f"\nStarting QDESCP-{self.args.program} with {len(self.args.files)} job(s)\n")

        atom_props = ["NMR Chemical Shifts"]
        
        if not self.args.files or any(Path(file).suffix.lower() != '.json' for file in self.args.files):
            self._error_exit("QDESCP-NMR requires one or more JSON input files")
        groups, directories = {}, {}
        for file in sorted({str(Path(file).resolve()) for file in self.args.files}):
            path = Path(file)
            match = re.fullmatch(r'(.*)_conf_(\d+)', path.stem)
            name = match.group(1) if match else path.stem
            if name in directories and directories[name] != path.parent:
                self._error_exit(f"NMR family {name} occurs in multiple directories; use distinct family names")
            directories[name] = path.parent
            groups.setdefault(name, []).append(file)

        for name, json_files in groups.items():
            json_files.sort(key=lambda file: extract_conf_index(Path(file).stem))
            try:
                get_boltz_props_nmr(
                    json_files, name, boltz_dir, self, atom_props,
                    self.args.nmr_atoms, self.args.nmr_slope, self.args.nmr_intercept,
                    self.args.nmr_experim, output_suffix=name if len(groups) > 1 else None,
                )
            except (KeyError, ValueError) as exc:
                self.args.log.write(f"x  No NMR average for {name}: {exc}")
