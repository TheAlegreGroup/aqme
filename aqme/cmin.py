r"""
Parameters
----------

General
+++++++

   files : str or list of str, default=None
     Input files. Formats accepted: SDF, XYZ (converted with Open Babel), or CSV.
     Lists can also be used
     (i.e. [FILE1.sdf, FILE2.sdf] or \*.sdf).
   smi : str, default=None
     SMILES to generate conformers with RDKit/CSEARCH before minimization.
     Requires name. CSEARCH sampling options are accepted without a sample cap.
   name : str, default=None
     Molecule name for smi input.
   input : str, default=''
     CSV with SMILES and code_name columns, plus optional CSEARCH settings
     (charge, mult, sample, constraints, complex_type, geom). CSV input is also
     accepted through files or csv_name. Generated SDF files are saved in a
     fresh CSEARCH folder next to the CMIN destination.
   program : str, default=xtb
     Geometry optimization backend. xTB uses TBLITE directly through ASE;
     machine-learning backends use FAMEX.
     Current options: 'xtb', 'tblite', 'aimnet2', 'mace', 'orb', 'so3lr', 'uma'.
     The 'xtb' and 'tblite' options use GFN2-xTB.
     Output filenames and SDF names append the requested method to the input
     stem (e.g. NAME_rdkit_xtb.sdf or NAME_crest_mace.sdf).
   w_dir_main : str, default=os.getcwd()
     Working directory
   destination : str, default=None
     Directory to create the output file(s)
   varfile : str, default=None
     Option to parse the variables using a yaml file (specify the filename)
   charge : int, default=None
     Charge for geometry optimization. If not set, read from SDF 'Real charge'
     property; if missing, infer the molecular formal charge.
   mult : int, default=None
     Multiplicity for geometry optimization. If not set, read from SDF 'Mult'
     property; if missing, infer it from the radical-electron count.
   ewin_cmin : float, default=50.0
     Energy window in kcal/mol to discard conformers after optimization.
   initial_energy_threshold : float, default=0.0001
     Energy difference in kcal/mol between unique conformers (first filter).
   energy_threshold : float, default=0.25
     Energy difference in kcal/mol between unique conformers (second filter).
   rms_threshold : float, default=0.25
     RMS difference threshold for the second filter.
   opt_fmax : float, default=0.05
     Convergence criterion (max force, eV/Å). Minima use ASE L-BFGS.
   opt_steps : int, default=1000
     Maximum number of optimization steps.
   constraints_atoms : list, default=[]
     Frozen atoms as [AT1, AT2, ...] or [[AT1], [AT2], ...]. Use atom-map
     numbers for mapped molecules, otherwise zero-based atom indices.
   constraints_dist : list of lists, default=[]
     Distance constraints for ASE FixInternals as [[AT1,AT2,DIST], ...].
   constraints_angle : list of lists, default=[]
     Angle constraints for ASE FixInternals as [[AT1,AT2,AT3,ANGLE], ...].
     Angles are specified in degrees.
   constraints_dihedral : list of lists, default=[]
     Dihedral constraints for ASE FixInternals as [[AT1,AT2,AT3,AT4,DIHEDRAL], ...].
     Dihedrals are specified in degrees.
   target : str, default='minima'
     Optimization target. Accepted values: 'minima' and 'ts'.
   freq : bool, default=False
     If True, calculates vibrational frequencies at the saved geometries after
     filtering and final clustering, without further optimization.
   prefix : str, default=''
     Prefix added to all output names.
   suffix : str, default=''
     Suffix added to all output names.
"""

#####################################################.
#          This file stores the CMIN class          #
#       Conformer refinement via TBLITE or FAMEX      #
#####################################################.

import os
import re
import sys
import time
import ast
import json
import contextlib
import functools
import threading
import shutil
import tempfile
import subprocess
import multiprocessing
from copy import copy
from importlib import import_module
import numpy as np
from pathlib import Path
import concurrent.futures

from rdkit.Chem import AllChem as Chem
from progress.bar import IncrementalBar
from rdkit.Geometry import Point3D

from aqme.utils import (
    load_variables,
    mol_from_sdf_or_mol_or_mol2,
    add_prefix_suffix,
    set_destination,
    famex_ref,
    is_nested_call,
    run_with_log_buffer,
    emit_task_log,
    nested_call,
    get_smiles_columns,
    read_csv_header,
    standardize_code_name,
)
from aqme.argument_parser import var_dict
from aqme.csearch import csearch as CSEARCH
from aqme.csearch.utils import (
    _translate_constraint_indices, generate_mol_from_csv, prepare_direct_smi,
)
from aqme.charge import resolve_charge_mult, store_charge_mult, xyz_frame_states
from aqme.atom_indices import (
    atom_map_to_index, integer_index, refresh_atom_map_metadata, write_mapped_sdf,
)
from aqme.filter import conformer_filters, cluster_conformers

SUPPORTED_CMIN_BACKENDS = {"xtb", "tblite", "aimnet2", "mace", "orb", "so3lr", "uma"}
# Import the calculator interfaces too, so missing native libraries and
# transitive dependencies are caught before any conformers are submitted.
BACKEND_IMPORTS = {
    "tblite": ("tblite.ase",),
    "aimnet2": ("torch",),
    "mace": ("torch", "mace.calculators"),
    "orb": (
        "torch",
        "orb_models.forcefield.pretrained",
        "orb_models.forcefield.inference.calculator",
    ),
    "so3lr": ("so3lr",),
    "uma": ("torch", "fairchem.core"),
}
EV_TO_KCAL = 23.0609  # 1 eV = 23.0609 kcal/mol


class CMINDependencyError(ImportError):
    """A backend dependency failed while starting an optimization."""


def _is_backend_dependency_error(exc):
    """Recognize dependency errors even when FAMEX wraps the ImportError."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        message = str(exc).lower()
        if isinstance(exc, ImportError) or any(
            marker in message
            for marker in ("missing required dependencies", "missing dependency")
        ):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


@functools.lru_cache(maxsize=1)
def _spawn_is_safe():
    """Whether "spawn" can start a process pool without re-running the caller.

    "spawn" (used on Windows/macOS, where "fork" is unavailable) re-imports the
    caller's main script in every worker, so it is only safe when that script
    guards its code with ``if __name__ == "__main__":``; otherwise each worker
    would redo the whole calculation. Interactive sessions/notebooks have no
    main file to re-import, so they are always safe. Cached because this only
    needs to be answered once per run, not once per input file.
    """
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if main_file is None:
        return True

    try:
        with open(main_file, "r", encoding="utf-8", errors="ignore") as script:
            return re.search(r"__name__\s*==\s*['\"]__main__['\"]", script.read()) is not None
    except OSError:
        return False


def normalize_cmin_backend(args):
    """Normalize the requested CMIN program and map xtb to tblite."""
    backend = getattr(args, "program", None) or "xtb"
    backend = str(backend).lower()

    if backend not in SUPPORTED_CMIN_BACKENDS:
        raise ValueError(
            f"Method '{backend}' is not supported. "
            f"Choose one of: {', '.join(sorted(SUPPORTED_CMIN_BACKENDS))}"
        )

    if backend == "xtb":
        backend = "tblite"

    args.program = backend
    return args


def cmin_output_name(name, program):
    """Append the requested method, preserving xTB's public name over its alias."""
    return f"{name}_{str(program or 'xtb').lower()}"


def _build_ase_atoms(mol, charge, mult):
    """Convert an RDKit Mol (single conformer) to an ASE Atoms object.

    Top-level counterpart of ``cmin._mol_to_ase_atoms``, kept as a free
    function so ``_run_famex_worker`` can call it without an instance
    (required for it to be picklable for ``ProcessPoolExecutor``).
    """
    from ase import Atoms

    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    positions = mol.GetConformer().GetPositions()  # Å
    atoms = Atoms(symbols=symbols, positions=positions)
    atoms.new_array('aqme_atom_index', np.arange(mol.GetNumAtoms()))
    atoms.info["charge"] = int(charge)
    atoms.info["spin"] = int(mult)
    return atoms


def _init_worker_env():
    """Pin each ProcessPoolExecutor worker to 1 thread for BLAS/OpenMP libs.

    Without this, every forked tblite worker would default to using all
    available cores, causing oversubscription across ``nprocs`` concurrent
    processes and non-reproducible timing/results.
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["BLIS_NUM_THREADS"] = "1"


def _run_famex_worker(mol, conf_name, charge, mult, constraints, program, target, fmax, steps):
    """Run a single TBLITE or FAMEX local optimization.

    Top-level (picklable) counterpart of ``cmin._optimize_with_famex``, used
    so that tblite optimisations can be dispatched to a ``ProcessPoolExecutor``
    (tblite is not thread-safe within a single process, so threads cannot run
    it concurrently; separate processes can). Takes and returns only plain/
    RDKit objects so it can be sent across process boundaries.

    Returns
    -------
    tuple : (mol, energy_kcal, success, log_message)
    """
    try:
        ase_atoms = _build_ase_atoms(mol, charge, mult)
        if program == "tblite":
            from aqme.tblite_backend import optimize
            result = optimize(ase_atoms, charge, mult, constraints, target, fmax, steps)
        else:
            import famex

            if constraints and 'fixinternals_' in constraints:
                from aqme.ase_constraints import coupled_famex_constraints
                constraints = coupled_famex_constraints(constraints)

            explorer = famex.Explorer(
                atoms=ase_atoms,
                backend=program,
                target=target,
                strategy="local",
                default_charge=charge,
                default_spin=mult,
                constraints=constraints,
                verbose=0,
            )
            result = explorer.run(fmax=fmax, steps=steps)

        if not result.get("converged", False):
            raise ValueError(f"Optimization did not converge within {steps} steps")

        optimised_atoms = result["optimized_atoms"]
        energy_ev = float(optimised_atoms.get_potential_energy())  # eV
        if not np.isfinite(energy_ev):
            raise ValueError("Optimization returned a non-finite energy")
        energy_kcal = energy_ev * EV_TO_KCAL

        positions = np.asarray(optimised_atoms.get_positions(), dtype=float)  # Å
        if positions.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(positions).all():
            raise ValueError("Optimization returned invalid atomic coordinates")
        if hasattr(optimised_atoms, 'get_chemical_symbols'):
            if optimised_atoms.get_chemical_symbols() != [a.GetSymbol() for a in mol.GetAtoms()]:
                raise ValueError("Optimization returned an atom ordering mismatch")
        if hasattr(optimised_atoms, 'arrays'):
            identities = optimised_atoms.arrays.get('aqme_atom_index')
            if identities is None or not np.array_equal(identities, np.arange(mol.GetNumAtoms())):
                raise ValueError("Optimization lost or reordered atom identity indices")
        conf = mol.GetConformer()
        for i, (x, y, z) in enumerate(positions):
            conf.SetAtomPosition(i, Point3D(x, y, z))

        message = f"\n   Converged. E = {energy_ev:.6f} eV  ({energy_kcal:.4f} kcal/mol)"
        return mol, energy_kcal, True, message

    except Exception as exc:
        # FAMEX versions can wrap missing dependencies in RuntimeError or
        # ValueError. Preserve those failures across process boundaries too.
        if _is_backend_dependency_error(exc):
            raise CMINDependencyError(str(exc)) from exc
        engine = "TBLITE" if program == "tblite" else "FAMEX"
        message = f"\nx  {engine} optimisation failed for {conf_name}: {exc}"
        return mol, 0.0, False, message


def _run_famex_serialized_worker(mol_data, *args):
    """Keep molecule, atom and private properties across both process hops."""
    mol, energy, ok, message = _run_famex_worker(Chem.Mol(mol_data), *args)
    flags = Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble
    return mol.ToBinary(flags), energy, ok, message


class cmin:
    _tblite_lock = threading.Lock()

    """
    Conformer refinement using TBLITE/ASE or optional FAMEX ML backends.

    Reads conformers from SDF files, optimizes their geometries, applies
    energy/RMSD filters, and writes the results to SDF format.

    Parameters
    ----------
    kwargs : keyword arguments
        Refer to the module docstring for the full list of options.
    """

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def __init__(self, **kwargs):
        start_time = time.time()
        self.success = True

        self.args = load_variables(kwargs, "cmin")
        # Keep the requested method before xtb is normalized to tblite internally.
        self._output_program = self.args.program or "xtb"
        self._validate_target()

        # Validate backend choice
        self._validate_program()

        self._csearch_file_options = {}
        self.args.files = self._prepare_smiles_inputs()

        # Check we have input files
        if not self.args.files:
            self.args.log.write(
                "\nx  No files were found! Make sure you use quotation marks "
                "if you are using * (i.e. --files \"*.sdf\")"
            )
            self.args.log.finalize()
            sys.exit(1)

        self.args.files = self._prepare_xyz_inputs(self.args.files)
        file_format = Path(self.args.files[0]).suffix.lower().lstrip(".")
        if file_format != "sdf":
            self.args.log.write(
                f"\nx  Only SDF input is supported in this version of CMIN "
                f"(got '.{file_format}'). Convert your files to SDF first."
            )
            self.args.log.finalize()
            sys.exit(1)

        bar = IncrementalBar(
            "\no  Number of finished jobs from CMIN", max=len(self.args.files)
        )

        if len(self.args.files) > 1 and self._use_process_pool():
            self._compute_cmin_files(bar)
        else:
            self._compute_cmin_files_serial(bar)

        bar.finish()

        elapsed = round(time.time() - start_time, 2)
        self.args.log.write(f"\nTime CMIN: {elapsed} seconds\n")
        self.args.log.finalize()

        if self._xyz_temp_dir:
            shutil.rmtree(self._xyz_temp_dir, ignore_errors=True)

        # Return to the original directory (important for Jupyter)
        os.chdir(self.args.initial_dir)

    def _compute_cmin_files_serial(self, bar):
        for sdf_file in self.args.files:
            self.mols, self.name = self._load_sdf(sdf_file)
            self.name = add_prefix_suffix(
                cmin_output_name(self.name, self._output_program), self.args
            )
            for index, mol in enumerate(self.mols, start=1):
                if mol is not None:
                    mol.SetProp("_Name", f"{self.name} {index}")
            self.args.log.write(f"\n\n   ----- {self.name} -----")

            self._setup_output_directories()
            # Apply CSV row settings before preparing conformer tasks. Each
            # executor is joined before restoring options or starting a new row.
            row_options = self._csearch_file_options.get(str(sdf_file), {})
            previous = {key: getattr(self.args, key) for key in row_options}
            try:
                for key, value in row_options.items():
                    setattr(self.args, key, value)
                if self.compute_cmin(sdf_file) is False:
                    self.success = False
            finally:
                for key, value in previous.items():
                    setattr(self.args, key, value)

            bar.next()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_program(self):
        """Check dependencies, requiring FAMEX only for ML backends."""
        try:
            self.args = normalize_cmin_backend(self.args)
        except ValueError as exc:
            self.args.log.write(f"\nx  {exc}")
            self.args.log.finalize()
            sys.exit(1)

        if self.args.program != "tblite":
            try:
                import famex
            except ImportError:
                self.args.log.write(
                    "\nx  FAMEX is not installed. Install it with: pip install famex==0.6.0"
                )
                self.args.log.finalize()
                sys.exit(1)

        self._validate_backend_dependencies()

    def _validate_backend_dependencies(self):
        """Stop once on unavailable backend dependencies, before starting jobs."""
        backend = self.args.program
        try:
            import_module("ase")
            for module in BACKEND_IMPORTS[backend]:
                import_module(module)
        except Exception as exc:
            self._abort_backend_dependency_error(exc)

    def _abort_backend_dependency_error(self, exc):
        """Report import-time or lazy backend dependency failures and stop."""
        backend = normalize_cmin_backend(self.args).program
        # These are installation hints, not required version checks.
        # Versions for MACE and torch were checked on PyPI on 2026-12-06.
        install_commands = {
            "tblite": (
                "conda install -c conda-forge tblite-python=0.8.0"
                if sys.platform == "win32" else "pip install tblite==0.8.0"
            ),
            "aimnet2": "pip install torch==2.15.0",
            "mace": "pip install torch==2.15.0\n   pip install mace-torch==0.3.17",
            "orb": 'pip install torch==2.15.0\n   pip install "orb-models>=0.7.0"',
            "so3lr": "pip install git+https://github.com/general-molecular-simulations/so3lr.git",
            "uma": 'pip install torch==2.15.0\n   pip install "fairchem-core>=2.25.0"',
        }
        commands = (
            "pip install ase"
            if getattr(exc, "name", None) == "ase"
            else install_commands[backend]
        )
        missing_symmetry = "molsymm" in str(exc).lower()
        if missing_symmetry:
            commands = "python -m pip install libmolsymm"
        message = (
            f"\nx  Required dependencies for CMIN backend '{backend}' are missing "
            f"or could not be loaded. Install them in the AQME environment with:\n   {commands}"
        )
        if missing_symmetry:
            message += (
                "\n   libmolsymm is a native FAMEX dependency. A C++20 compiler is "
                "required when no wheel matches your Python/platform. On Windows, "
                "install Microsoft C++ Build Tools with the Desktop development "
                "with C++ workload, then retry from its developer prompt."
            )
        elif backend == "tblite" and sys.platform == "win32":
            message += (
                "\n   TBLITE has no prebuilt Windows wheels on PyPI. "
                "Use the conda-forge Python package to avoid compiling it from source."
            )
        if backend == "orb":
            message += "\n   ORB requires Python 3.12 or newer."
        # FAMEX can include its own pip suggestion in a lazy-loading error.
        # Replace it too, including when the user selected the xtb alias.
        detail = str(exc).replace("\u274c", "x  ")
        if backend == "tblite" and sys.platform == "win32":
            detail = re.sub(
                r"pip install tblite(?:==[^\s'\";,)]+)?",
                install_commands[backend],
                detail,
            )
        self.args.log.write(f"{message}\n   Error: {detail}")
        for name in ("sdwriterall", "sdwriter"):
            writer = getattr(self, name, None)
            if writer is not None:
                writer.close()
        self.args.log.finalize()
        if getattr(self, "_xyz_temp_dir", None):
            shutil.rmtree(self._xyz_temp_dir, ignore_errors=True)
        if getattr(self.args, "initial_dir", None):
            os.chdir(self.args.initial_dir)
        sys.exit(1)

    def _validate_target(self):
        """Validate and normalize the requested optimization target."""
        target = getattr(self.args, "target", None)
        if target in [None, ""]:
            target = "minima"

        target = str(target).lower()
        if target not in {"minima", "ts"}:
            self.args.log.write(
                "\nx  Invalid target value. Choose 'minima' or 'ts'."
            )
            self.args.log.finalize()
            sys.exit(1)

        self.args.target = target

    def _get_famex_target(self):
        """Return the target for either optimization backend."""
        return "ts" if getattr(self.args, "target", "minima") == "ts" else "minima"

    def _log_famex_citation(self):
        """Log the recommended FAMEX citation the first time it is used."""
        if self.args.program == "tblite":
            return
        if getattr(self, "_famex_citation_logged", False):
            return
        if is_nested_call():
            self._famex_citation_logged = True
            return

        self.args.log.write(f"\n   Please cite FAMEX as:\n   {famex_ref}")
        self._famex_citation_logged = True

    # ------------------------------------------------------------------
    # I/O helpers
    # ------------------------------------------------------------------

    def _input_error(self, message):
        self.args.log.write(f"\nx  {message}")
        self.args.log.finalize()
        sys.exit(1)

    def _prepare_smiles_inputs(self):
        """Resolve one SMILES/CSV source, or retain existing geometry inputs."""
        csv_files = [file for file in self.args.files if Path(file).suffix.lower() == ".csv"]
        sources = [value for value in (self.args.smi, self.args.input, self.args.csv_name)
                   if value not in (None, "")]
        if self.args.files:
            sources.append(self.args.files)
        if len(sources) > 1:
            self._input_error("Use only one input source: smi, input, csv_name, or files.")
        if self.args.smi is not None:
            return self.initial_csearch_run()
        csv_input = self.args.input or self.args.csv_name
        if csv_files:
            if len(self.args.files) != 1:
                self._input_error("Provide one CSV at a time, without SDF/XYZ files.")
            csv_input = csv_files[0]
        if csv_input:
            csv_input = Path(csv_input).expanduser().resolve()
            if csv_input.suffix.lower() != ".csv" or not csv_input.is_file():
                self._input_error(f"Provide an existing CSV with SMILES and code_name columns: {csv_input}")
            return self.initial_csearch_run(csv_input)
        return self.args.files

    def initial_csearch_run(self, csv_input=None):
        """Finish RDKit conformer generation before starting CMIN workers.

        Keep every CSV name, including repeated SMILES, so atom maps and
        per-row constraints are generated independently. Only SDFs from this
        invocation are handed to CMIN; previous CSEARCH results are excluded.
        """
        generation_args = copy(self.args)
        # CMIN adds these once to the generated SDF stem, as for geometry input.
        generation_args.prefix = generation_args.suffix = ""
        if csv_input is None:
            jobs = prepare_direct_smi(generation_args)
        else:
            import pandas as pd

            try:
                plain, suffixed = get_smiles_columns(read_csv_header(csv_input))
                frame = standardize_code_name(pd.read_csv(csv_input))
                if "code_name" not in frame.columns or not (plain or suffixed):
                    raise ValueError("The CSV must contain code_name and SMILES (or SMILES_<name>) columns.")
                if frame.empty or frame["code_name"].isna().any():
                    raise ValueError("The CSV must contain rows with nonempty code_name values.")
                columns = [plain] if plain else [column for column, _ in suffixed]
                jobs = [
                    generate_mol_from_csv(generation_args, frame, row, frame.columns.get_loc(column))
                    for column in columns for row in range(len(frame))
                ]
                jobs = [job for job in jobs if job is not None]
            except (ValueError, KeyError) as exc:
                self._input_error(str(exc))

        names = [str(job[1]) for job in jobs]
        if len({name.casefold() for name in names}) != len(names):
            self._input_error("Repeated CSEARCH output names. Use unique code_name values.")
        if not jobs:
            self._input_error("No SMILES were found for conformer generation.")

        root = set_destination(self, "CMIN").parent / "CSEARCH"
        destination = root
        index = 0
        while True:
            try:
                destination.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                index += 1
                destination = root.with_name(f"{root.name}_{index}")

        # Forward CSEARCH options, but never reload a varfile that could replace
        # the RDKit program/destination with CMIN's backend/output directory.
        kwargs = {key: getattr(generation_args, key) for key in var_dict}
        kwargs.update(
            program="rdkit", input=str(csv_input) if csv_input else "",
            smi=self.args.smi if csv_input is None else None,
            files=[], csv_name=None, varfile=None, command_line=False,
            destination=str(destination), output=".sdf", nodup_check=True,
            csearch=False, cmin=False, qdescp=False, qprep=False, qcorr=False,
        )
        self.args.log.write(f"\no  Generating initial conformers with CSEARCH in {destination}")
        try:
            with nested_call():
                search = CSEARCH(**kwargs)
        finally:
            os.chdir(self.args.initial_dir)
        self.success = self.success and getattr(search, "success", True)

        files = []
        matched_names = set()
        jobs_by_name = sorted(jobs, key=lambda job: len(str(job[1])), reverse=True)
        for file in sorted(destination.glob("*.sdf")):
            for job in jobs_by_name:
                if file.stem.startswith(f"{job[1]}_"):
                    files.append(str(file))
                    matched_names.add(str(job[1]))
                    self._csearch_file_options[str(file)] = dict(zip(
                        ("constraints_atoms", "constraints_dist", "constraints_angle",
                         "constraints_dihedral", "sample"),
                        (*job[4:8], job[10]),
                    ))
                    break
        for name in names:
            if name not in matched_names:
                self.success = False
                self.args.log.write(f"\nx  CSEARCH produced no conformers for {name}.")
        if not files:
            self._input_error("CSEARCH did not produce any conformers for CMIN.")
        return files

    def _prepare_xyz_inputs(self, files):
        """Convert XYZ inputs to temporary SDF files without logging."""
        xyz_files = [file for file in files if Path(file).suffix.lower() == ".xyz"]
        self._xyz_temp_dir = tempfile.mkdtemp() if xyz_files else None
        prepared_files = []
        for file in files:
            if Path(file).suffix.lower() != ".xyz":
                prepared_files.append(file)
                continue

            sdf_file = Path(self._xyz_temp_dir) / Path(file).with_suffix(".sdf").name
            subprocess.run(
                ["obabel", "-ixyz", file, "-osdf", f"-O{sdf_file}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, check=True)
            states = xyz_frame_states(file)
            mols = list(Chem.SDMolSupplier(str(sdf_file), removeHs=False, sanitize=False))
            if len(mols) != len(states):
                raise ValueError(f'XYZ conversion changed the number of frames in {file}')
            writer = Chem.SDWriter(str(sdf_file))
            for mol, (charge, mult) in zip(mols, states):
                if mol is not None:
                    store_charge_mult(mol, *resolve_charge_mult(
                        self.args.charge, self.args.mult, file_charge=charge, file_mult=mult
                    ))
                    write_mapped_sdf(writer, mol)
            writer.close()
            prepared_files.append(str(sdf_file))
        return prepared_files

    def _load_sdf(self, sdf_file):
        """Load molecules from an SDF file.

        Returns
        -------
        tuple : (list[Mol], str)
            Molecule objects and the base name (stem of the file).
        """
        try:
            mols = mol_from_sdf_or_mol_or_mol2(sdf_file, "cmin", self.args)
        except OSError:
            path = Path(self.args.initial_dir) / sdf_file
            mols = mol_from_sdf_or_mol_or_mol2(str(path), "cmin", self.args)

        name = Path(sdf_file).stem
        return mols, name

    def _setup_output_directories(self):
        """Create CMIN output folders and open SDWriters."""
        self.cmin_folder = set_destination(self, "CMIN")
        self.cmin_folder.mkdir(exist_ok=True, parents=True)
        self.cmin_folder.joinpath("All_confs").mkdir(exist_ok=True, parents=True)

        all_confs_path = self.cmin_folder / "All_confs" / (
            f"{self.name}_all_confs{self.args.output}"
        )
        self.sdwriterall = Chem.SDWriter(str(all_confs_path))

        filtered_path = self.cmin_folder / (
            f"{self.name}{self.args.output}"
        )
        self.sdwriter = Chem.SDWriter(str(filtered_path))

    # ------------------------------------------------------------------
    # Charge / multiplicity
    # ------------------------------------------------------------------

    def _read_charge_mult_from_sdf(self, sdf_file):
        """Read 'Real charge' and 'Mult' properties written by CSEARCH."""
        charge, mult = None, None
        try:
            def _parse_int_like(raw_value):
                """Parse numeric strings like '1', '1.0', '+1', '-1.000' into int."""
                token = str(raw_value).strip().split()[0]
                return int(round(float(token)))

            with open(sdf_file, "r") as fh:
                lines = fh.readlines()
            charge_found = mult_found = False
            for i, line in enumerate(lines):
                # Support common SDF header variants, e.g.:
                # >  <Real charge>  (1)
                # > <Real charge>
                # >  <Mult>  (1)
                if "<Real charge>" in line:
                    charge = _parse_int_like(lines[i + 1])
                    charge_found = True
                if "<Mult>" in line:
                    mult = _parse_int_like(lines[i + 1])
                    mult_found = True
                if charge_found and mult_found:
                    break
        except Exception:
            pass
        return charge, mult

    def _determine_charge_mult(self, sdf_file):
        """Return (charge, mult) to pass to the optimization backend.

        Priority: user arg > SDF property > default (0, 1).
        """
        file_charge, file_mult = self._read_charge_mult_from_sdf(sdf_file)

        charge = self.args.charge if self.args.charge is not None else (
            file_charge if file_charge is not None else 0
        )
        mult = self.args.mult if self.args.mult is not None else (
            file_mult if file_mult is not None else 1
        )

        if self.args.charge is None and file_charge is None:
            self.args.log.write(
                "\n   No charge found - defaulting to 0. "
                "Set charge= or add 'Real charge' to SDF."
            )
        if self.args.mult is None and file_mult is None:
            self.args.log.write(
                "\n   No multiplicity found - defaulting to 1. "
                "Set mult= or add 'Mult' to SDF."
            )

        return int(charge), int(mult)
    # ------------------------------------------------------------------
    # Core geometry optimization
    # ------------------------------------------------------------------

    def _mol_to_ase_atoms(self, mol, charge, mult):
        """Convert an RDKit Mol (single conformer) to an ASE Atoms object."""
        try:
            from ase import Atoms
        except ImportError:
            self.args.log.write(
                "\nx  ASE is not installed. Install it with: pip install ase"
            )
            self.args.log.finalize()
            sys.exit(1)

        symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        positions = mol.GetConformer().GetPositions()  # Å
        atoms = Atoms(symbols=symbols, positions=positions)
        atoms.new_array('aqme_atom_index', np.arange(mol.GetNumAtoms()))
        atoms.info["charge"] = int(charge)
        atoms.info["spin"] = int(mult)
        return atoms

    def _update_mol_from_ase(self, mol, ase_atoms):
        """Write optimised ASE coordinates back into the RDKit conformer (in-place)."""
        positions = ase_atoms.get_positions()  # Å
        conf = mol.GetConformer()
        for i, (x, y, z) in enumerate(positions):
            conf.SetAtomPosition(i, Point3D(x, y, z))

    def _get_atom_map_to_idx(self, mol):
        """Return atom-map-number to RDKit-index mapping, if present."""
        return atom_map_to_index(mol)

    def _prepare_constraint_indices(self, mol, constraints, n_indices):
        """Translate atom-map numbers when available, otherwise keep direct indices."""
        constraints = self._as_constraint_list(constraints)
        if len(constraints) == 0:
            return []

        if n_indices == 1:
            constraints = [
                list(item) if isinstance(item, (list, tuple, np.ndarray)) else [item]
                for item in constraints
            ]
            for item in constraints:
                if len(item) != 1:
                    raise ValueError("constraints_atoms entries must specify exactly one atom")
                try:
                    index = int(item[0])
                    if index != float(item[0]):
                        raise ValueError
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError("constraints_atoms must contain integer atom indices") from exc
                item[0] = index

        map_to_idx = self._get_atom_map_to_idx(mol)
        if map_to_idx:
            return _translate_constraint_indices(
                constraints,
                map_to_idx,
                n_indices=n_indices,
                log=self.args.log,
            )

        return [list(constraint) for constraint in constraints]

    def _as_constraint_list(self, constraints):
        """Return constraints as a regular list without numpy truth-value ambiguity."""
        if constraints is None:
            return []
        if isinstance(constraints, str):
            return ast.literal_eval(constraints)
        if isinstance(constraints, np.ndarray):
            return constraints.tolist()
        return constraints

    def _add_fixinternals_specs(
        self, specs, constraints, n_indices, famex_type, arg_name, n_atoms
    ):
        """Append validated FAMEX FixInternals specs from AQME nested constraints."""
        for constraint in constraints:
            if not isinstance(constraint, (list, tuple, np.ndarray)):
                raise ValueError(
                    f"\nx  {arg_name} must be a list of lists. Invalid entry: {constraint}"
                )

            if len(constraint) != n_indices + 1:
                raise ValueError(
                    f"\nx  {arg_name} entries must contain {n_indices} atom index(es) "
                    f"and one target value. Invalid entry: {constraint}"
                )

            try:
                atom_indices = [integer_index(idx) for idx in constraint[:n_indices]]
                target_value = float(constraint[n_indices])
                if not np.isfinite(target_value) or len(set(atom_indices)) != n_indices:
                    raise ValueError("Constraint targets must be finite and atom indices distinct")
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"\nx  Invalid numeric value in {arg_name}: {constraint}"
                ) from exc

            for atom_idx in atom_indices:
                if atom_idx < 0 or atom_idx >= n_atoms:
                    raise ValueError(
                        f"\nx  Atom index {atom_idx} in {arg_name} is out of range "
                        f"for a molecule with {n_atoms} atoms."
                    )

            indices_str = ",".join(str(idx) for idx in atom_indices)
            specs.append(f"fixinternals_{famex_type} {indices_str} value={target_value}")

    def _build_famex_constraints(self, mol):
        """Builds FAMEX constraints using local copies to prevent accumulation."""
        atom_map_to_index(mol)
        
        # Get user-defined constraints from the command line/args
        user_dist = self._as_constraint_list(getattr(self.args, "constraints_dist", []))
        
        # Combine with automatic haptic constraints (returned as a new list)
        constraints_dist = self._apply_automatic_metal_constraints(mol, user_dist)
        
        constraints_angle = self._as_constraint_list(getattr(self.args, "constraints_angle", []))
        constraints_dihedral = self._as_constraint_list(getattr(self.args, "constraints_dihedral", []))
        constraints_atoms = self._as_constraint_list(getattr(self.args, "constraints_atoms", []))

        if not any(len(c) > 0 for c in [constraints_atoms, constraints_dist, constraints_angle, constraints_dihedral]):
            return None

        n_atoms = mol.GetNumAtoms()
        # Translate the combined list of map numbers to RDKit indices
        constraints_dist = self._prepare_constraint_indices(mol, constraints_dist, 2)
        constraints_angle = self._prepare_constraint_indices(mol, constraints_angle, 3)
        constraints_dihedral = self._prepare_constraint_indices(mol, constraints_dihedral, 4)
        constraints_atoms = self._prepare_constraint_indices(mol, constraints_atoms, 1)

        specs = []
        frozen_indices = sorted({item[0] for item in constraints_atoms})
        if any(index < 0 or index >= n_atoms for index in frozen_indices):
            raise ValueError(f"constraints_atoms contains an atom index outside 0..{n_atoms - 1}")
        if frozen_indices:
            specs.append("fix " + ",".join(str(index) for index in frozen_indices))
        self._add_fixinternals_specs(specs, constraints_dist, 2, "bond", "constraints_dist", n_atoms)
        self._add_fixinternals_specs(specs, constraints_angle, 3, "angle", "constraints_angle", n_atoms)
        self._add_fixinternals_specs(specs, constraints_dihedral, 4, "dihedral", "constraints_dihedral", n_atoms)

        constraints_str = "; ".join(specs)
        self.args.log.write(f"\n   Applying constraints: {constraints_str}")
        return constraints_str

    def _optimize_with_famex(self, mol, conf_name, charge, mult, constraints=None):
        """Run a single TBLITE or FAMEX local optimization.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule with exactly one conformer.
        conf_name : str
            Label for logging.
        charge : int
            Total molecular charge.
        mult : int
            Spin multiplicity.

        Returns
        -------
        tuple : (mol, energy_kcal, success)
        """
        engine = "TBLITE" if self.args.program == "tblite" else "FAMEX"
        self.args.log.write(f"\no  {engine} optimisation [{self.args.program}] ({conf_name})")

        target = self._get_famex_target()
        fmax = getattr(self.args, "opt_fmax", 0.05)
        steps = getattr(self.args, "opt_steps", 1000)

        if self.args.program == "tblite":
            with cmin._tblite_lock:
                # Redirect to os.devnull to avoid buffering large strings.
                with open(os.devnull, "w", encoding="utf-8") as devnull:
                    with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                        mol, energy_kcal, success, message = _run_famex_worker(
                            mol, conf_name, charge, mult, constraints,
                            self.args.program, target, fmax, steps
                        )
        else:
            mol, energy_kcal, success, message = _run_famex_worker(
                mol, conf_name, charge, mult, constraints,
                self.args.program, target, fmax, steps
            )

        self.args.log.write(message)
        return mol, energy_kcal, success

    def _calculate_frequencies(self, mol, conf_label, charge, mult):
        """Calculate frequencies at a saved conformer with its selected backend."""
        engine = "TBLITE" if self.args.program == "tblite" else "FAMEX"
        self.args.log.write(f"\no  {engine} frequency calculation [{self.args.program}] ({conf_label})")

        try:
            ase_atoms = self._mol_to_ase_atoms(mol, charge, mult)

            # Attach the backend directly: even one optimization step can move
            # this geometry away from the conformer written to the final SDF.
            lock = cmin._tblite_lock if self.args.program == "tblite" else contextlib.nullcontext()
            with open(os.devnull, "w", encoding="utf-8") as devnull:
                with lock, contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                    active_atoms = ase_atoms
                    if self.args.program == "tblite":
                        from aqme.tblite_backend import calculate_frequencies
                        frequencies, normal_modes = calculate_frequencies(active_atoms, charge, mult)
                    else:
                        from famex.backends import create_calculator
                        from famex.analysis.frequency import FrequencyAnalysis
                        calc = create_calculator(
                            backend=self.args.program, model_name=None, model_path=None,
                            device=None, default_charge=charge, default_spin=mult,
                            charge=charge, mult=mult, needs_hessian=True, verbose=0,
                        )
                        freq_analyzer = FrequencyAnalysis(active_atoms, calc, verbose=0)
                        frequencies = freq_analyzer.get_frequencies()
                        normal_modes = freq_analyzer.get_normal_modes() # Returns (3N x M) matrix

            freq_values = [float(freq) for freq in np.asarray(frequencies).ravel()]
            imaginary_analysis = []
            for i, freq in enumerate(freq_values):
                if freq < 0.0:
                    mode_vectors = normal_modes[:, i].reshape(-1, 3)
                    displacements = np.linalg.norm(mode_vectors, axis=1)
                    imaginary_analysis.append(
                        {
                            "frequency": float(freq),
                            "top_atoms": [
                                {
                                    "atom_idx": int(atom_idx),
                                    "symbol": active_atoms.get_chemical_symbols()[atom_idx],
                                    "displacement": float(displacements[atom_idx]),
                                }
                                for atom_idx in np.argsort(displacements)[::-1][:5]
                            ],
                        }
                    )
            return {
                "conf_label": conf_label,
                "frequencies": freq_values,
                "n_negative": int(sum(1 for freq in freq_values if freq < 0.0)),
                "imaginary_analysis": imaginary_analysis,
            }

        except Exception as exc:
            if _is_backend_dependency_error(exc):
                self._abort_backend_dependency_error(exc)
            self.args.log.write(
                f"\nx  {engine} frequency calculation failed for {conf_label}: {exc}"
            )
            return None

    def _write_frequencies_report(self, freq_results):
        """Write the combined frequency report to a single file."""
        freq_file = self.cmin_folder / "frecuencies.dat"
        target = getattr(self.args, "target", "minima")

        one_negative = [item["conf_label"] for item in freq_results if item["n_negative"] == 1]
        two_or_more = [
            item["conf_label"] for item in freq_results if item["n_negative"] >= 2
        ]
        none = [item["conf_label"] for item in freq_results if item["n_negative"] == 0]

        with open(freq_file, "w", encoding="utf-8") as fh:
            fh.write(f"CMIN frequencies report for {self.name}\n")
            fh.write(f"Target: {target}\n")
            fh.write(f"Program: {self.args.program}\n\n")

            if target == "ts":
                fh.write("TS frequency summary\n")
                fh.write(
                    f"One negative frequency: {', '.join(one_negative) if one_negative else 'none'}\n"
                )
                fh.write(
                    f"Two or more negative frequencies: {', '.join(two_or_more) if two_or_more else 'none'}\n"
                )
                fh.write(
                    f"No negative frequencies: {', '.join(none) if none else 'none'}\n\n"
                )
                self.args.log.write("\no  TS frequency summary")
                self.args.log.write(
                    f"\n   One negative frequency: "
                    f"{', '.join(one_negative) if one_negative else 'none'}"
                )
                self.args.log.write(
                    f"\n   Two or more negative frequencies: "
                    f"{', '.join(two_or_more) if two_or_more else 'none'}"
                )
                self.args.log.write(
                    f"\n   No negative frequencies: "
                    f"{', '.join(none) if none else 'none'}"
                )

            if not freq_results:
                fh.write("No frequency calculations were performed.\n")
                self.args.log.write(
                    f"\no  Frequencies report saved to {freq_file}"
                )
                return freq_file

            for item in freq_results:
                fh.write(f"Conformer: {item['conf_label']}\n")
                if "sdf_file" in item:
                    fh.write(f"SDF file: {item['sdf_file']}\n")
                    fh.write(f"SDF record (1-based): {item['sdf_record']}\n")
                fh.write(f"Negative frequencies: {item['n_negative']}\n")
                fh.write(f"Frequencies (cm^-1): {item['frequencies']}\n")
                if item["imaginary_analysis"]:
                    for analysis in item["imaginary_analysis"]:
                        fh.write(
                            f"  Imaginary frequency: {analysis['frequency']:.2f} cm^-1\n"
                        )
                        fh.write("  Top moving atoms:\n")
                        for atom in analysis["top_atoms"]:
                            fh.write(
                                f"    Atom {atom['atom_idx']} ({atom['symbol']}) : "
                                f"{atom['displacement']:.4f}\n"
                            )
                fh.write("\n")

        self.args.log.write(f"\no  Frequencies report saved to {freq_file}")
        return freq_file

    # ------------------------------------------------------------------
    # Main compute loop
    # ------------------------------------------------------------------

    def _use_process_pool(self):
        """TBLITE needs separate processes; only spawn from a safe entry point."""
        return (
            int(getattr(self.args, "nprocs", None) or 1) > 1
            and self.args.program == "tblite"
            and ("fork" in multiprocessing.get_all_start_methods() or _spawn_is_safe())
        )

    def _prepare_cmin_tasks(self):
        """Resolve each record's state and constraints before scheduling it."""
        # Prepare the list of tasks (skipping None values)
        tasks = []
        for i, mol in enumerate(self.mols):
            if mol is not None:
                charge, mult = resolve_charge_mult(
                    getattr(self.args, 'charge', None), getattr(self.args, 'mult', None), mol
                )
                store_charge_mult(mol, charge, mult)
                conf_name = f"{self.name}_conf_{i}"
                tasks.append((mol, conf_name, charge, mult))
        if not tasks:
            self.args.log.write(
                f"\nx  No valid initial conformers found for {self.name}."
            )
            return [], []

        for charge, mult in dict.fromkeys((task[2], task[3]) for task in tasks):
            self.args.log.write(f"\n   charge={charge}  mult={mult}  program={self.args.program}")

        self._log_famex_citation()
        constraints = self._build_famex_constraints(tasks[0][0])
        # SDF records are independent graphs; resolve user labels separately
        # for each conformer before any worker starts.
        task_constraints = [self._build_famex_constraints(task[0]) for task in tasks[1:]]
        return tasks, [constraints, *task_constraints]

    def _submit_cmin_task(self, executor, task, constraints):
        return executor.submit(
            _run_famex_serialized_worker,
            task[0].ToBinary(Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble),
            *task[1:], constraints, self.args.program, self._get_famex_target(),
            getattr(self.args, "opt_fmax", 0.05), getattr(self.args, "opt_steps", 1000),
        )

    def _compute_cmin_files(self, bar):
        """Share one process pool across files, including single-record SDFs."""
        start_method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        groups = []
        warmed_up = False
        self.args.log.write(
            f"\no  Optimizing conformers across {len(self.args.files)} SDF files "
            f"with up to {self.args.nprocs} worker processes."
        )
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=int(self.args.nprocs), mp_context=multiprocessing.get_context(start_method),
            initializer=_init_worker_env,
        ) as executor:
            for sdf_file in self.args.files:
                # Each molecule owns its options and output state. Writers are
                # opened only when collecting results, never in the workers.
                runner = copy(self)
                runner.args = copy(self.args)
                for key, value in self._csearch_file_options.get(str(sdf_file), {}).items():
                    setattr(runner.args, key, value)
                runner.mols, runner.name = runner._load_sdf(sdf_file)
                runner.name = add_prefix_suffix(cmin_output_name(runner.name, self._output_program), runner.args)
                for index, mol in enumerate(runner.mols, start=1):
                    if mol is not None:
                        mol.SetProp("_Name", f"{runner.name} {index}")
                prepared = run_with_log_buffer(runner._prepare_cmin_tasks, self.args.log)
                if prepared[2] is not None:
                    emit_task_log(prepared, self.args.log)
                tasks, constraints = prepared[0]
                initial = None
                # Check lazy calculator dependencies once for the whole batch,
                # rather than serializing the first conformer of every file.
                if tasks and not warmed_up:
                    initial = run_with_log_buffer(runner._optimize_with_famex, self.args.log, *tasks[0], constraints[0])
                    if isinstance(initial[2], ImportError):
                        self.args.log.write(f"\n\n   ----- {runner.name} -----")
                        emit_task_log(prepared, self.args.log)
                        for message in initial[1]:
                            self.args.log.write(message)
                        runner._abort_backend_dependency_error(initial[2])
                    warmed_up = True
                offset = 1 if initial is not None else 0
                pending = [runner._submit_cmin_task(executor, task, spec)
                           for task, spec in zip(tasks[offset:], constraints[offset:])]
                groups.append((runner, prepared, tasks, initial, pending))

            # Process workers have independent output streams. Collect each
            # molecule in input order while later molecules keep optimizing.
            for runner, prepared, tasks, initial, pending in groups:
                self.args.log.write(f"\n\n   ----- {runner.name} -----")
                emit_task_log(prepared, self.args.log)
                outmols, cenergy = [], []
                offset = 0
                if initial is not None:
                    mol, energy, ok = emit_task_log(initial, self.args.log)
                    if ok:
                        store_charge_mult(mol, tasks[0][2], tasks[0][3])
                        outmols.append(Chem.Mol(mol))
                        cenergy.append(energy)
                    offset = 1
                for future, task in zip(pending, tasks[offset:]):
                    self.args.log.write(f"\no  TBLITE optimisation [{runner.args.program}] ({task[1]})")
                    try:
                        data, energy, ok, message = future.result()
                        self.args.log.write(message)
                        if ok:
                            mol = Chem.Mol(data)
                            store_charge_mult(mol, task[2], task[3])
                            outmols.append(mol)
                            cenergy.append(energy)
                    except ImportError as exc:
                        runner._abort_backend_dependency_error(exc)
                    except Exception as exc:
                        self.success = False
                        self.args.log.write(f"\nx  A parallel worker crashed: {exc}")
                runner._setup_output_directories()
                if runner._write_cmin_results(outmols, cenergy) is False:
                    self.success = False
                bar.next()

    def compute_cmin(self, sdf_file):
        """Write optimized conformers and return whether any were saved."""
        cenergy, outmols = [], []
        nprocs = max(1, int(getattr(self.args, "nprocs", None) or 1))
        tasks, all_constraints = self._prepare_cmin_tasks()
        if not tasks:
            self.sdwriterall.close()
            self.sdwriter.close()
            return False
        constraints, task_constraints = all_constraints[0], all_constraints[1:]

        # Some backends import dependencies only when creating or running the
        # calculator. Finish the first job before launching the rest, so those
        # failures produce one installation message instead of a failed batch.
        try:
            mol, energy, ok = self._optimize_with_famex(*tasks[0], constraints)
        except ImportError as exc:
            self._abort_backend_dependency_error(exc)
        if ok:
            store_charge_mult(mol, tasks[0][2], tasks[0][3])
            outmols.append(Chem.Mol(mol))
            cenergy.append(energy)
        tasks = tasks[1:]

        # tblite is not thread-safe within a single process (hence
        # _tblite_lock, which fully serialises the ThreadPoolExecutor below).
        # Separate OS processes don't share that state, so real parallelism
        # for tblite requires a ProcessPoolExecutor. "fork" (Linux/HPC) is
        # always safe; "spawn" (Windows/macOS) re-imports the caller's main
        # script in every worker, so it is only used when that script guards
        # its code with `if __name__ == "__main__":` (_spawn_is_safe() is
        # never even called on platforms with fork, short-circuited by the
        # "or" below). Everything else keeps using threads.
        start_method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        use_processes = self._use_process_pool()

        if use_processes:
            for task in tasks:
                self.args.log.write(f"\no  TBLITE optimisation [{self.args.program}] ({task[1]})")

            executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=nprocs, mp_context=multiprocessing.get_context(start_method),
                initializer=_init_worker_env,
            )
            submit = lambda task, task_constraint: self._submit_cmin_task(executor, task, task_constraint)
        else:
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=nprocs)
            submit = lambda task, task_constraint: executor.submit(
                run_with_log_buffer, self._optimize_with_famex,
                self.args.log, *task, task_constraint
            )

        with executor:
            futures_list = [submit(task, spec) for task, spec in zip(tasks, task_constraints)]
            # Flush only after all worker output suppression contexts have ended.
            concurrent.futures.wait(futures_list)

            # Preserve input order for equal energies, regardless of completion order.
            for future, task in zip(futures_list, tasks):
                try:
                    result = future.result()
                    if not use_processes:
                        result = emit_task_log(result, self.args.log)
                    if result is not None:
                        if use_processes:
                            mol_data, energy, ok, message = result
                            mol = Chem.Mol(mol_data)
                            self.args.log.write(message)
                        else:
                            mol, energy, ok = result
                        if ok:
                            store_charge_mult(mol, task[2], task[3])
                            pmol = Chem.Mol(mol)
                            outmols.append(pmol)
                            cenergy.append(energy)
                except ImportError as exc:
                    for pending in futures_list:
                        pending.cancel()
                    self._abort_backend_dependency_error(exc)
                except Exception as exc:
                    self.success = False
                    self.args.log.write(f"\nx  A parallel worker crashed: {exc}")

        return self._write_cmin_results(outmols, cenergy)

    def _write_cmin_results(self, outmols, cenergy):
        """Filter and write one molecule after its optimization jobs finish."""
        if not cenergy:
            self.args.log.write(
                f"\nx  No conformers were successfully optimised for {self.name}."
            )
            self.sdwriterall.close()
            self.sdwriter.close()
            return False

        # Sort by energy
        cids = list(range(len(outmols)))
        sorted_cids = sorted(cids, key=lambda cid: cenergy[cid])

        # Add properties
        for cid in sorted_cids:
            outmols[cid].SetProp("Energy", str(cenergy[cid]))

        # Write all conformers before filtering
        for cid in sorted_cids:
            write_mapped_sdf(self.sdwriterall, outmols[cid])
        self.sdwriterall.close()

        # Apply energy + RMSD filters
        self.args.log.write(
            f"o  Applying filters after {self.args.program} minimisation"
        )
        state_groups = {}
        for cid in sorted_cids:
            state_groups.setdefault(resolve_charge_mult(mol=outmols[cid]), []).append(cid)
        selected_cids = []
        for cids in state_groups.values():
            selected_cids.extend(conformer_filters(self, cids, cenergy, outmols))
        selected_cids.sort(key=lambda cid: cenergy[cid])

        # Write filtered conformers
        filtered_mols = [outmols[cid] for cid in selected_cids]

        for mol in filtered_mols:
            write_mapped_sdf(self.sdwriter, mol)
        self.sdwriter.close()

        final_count = len(filtered_mols)
        if (
            self.args.auto_cluster
            and hasattr(self.args, "sample")
            and len(filtered_mols) > int(self.args.sample)
        ):
            self.args.log.write(
                f"\no  Applying final Butina clustering after minimisation "
                f"filters ({self.name})"
            )
            output_sdf = self.cmin_folder / (self.name + self.args.output)
            groups = {}
            for mol in filtered_mols:
                groups.setdefault(resolve_charge_mult(mol=mol), []).append(mol)
            clustered_mols = []
            for group in groups.values():
                if len(group) > int(self.args.sample):
                    group = cluster_conformers(self, group, "rdkit", output_sdf, self.name, int(self.args.sample))
                clustered_mols.extend(group)
            with Chem.SDWriter(str(output_sdf)) as writer:
                for mol in clustered_mols:
                    write_mapped_sdf(writer, mol)
            filtered_mols = clustered_mols
            final_count = len(clustered_mols)

        # Analyze only the final saved conformers, in their SDF record order.
        if getattr(self.args, "freq", False):
            freq_results = []
            output_sdf = self.cmin_folder / (self.name + self.args.output)
            # Use the coordinates as serialized in the SDF, including its
            # coordinate precision, so each report identifies an exact record.
            saved_mols = mol_from_sdf_or_mol_or_mol2(str(output_sdf), "cmin", self.args)
            for i, mol in enumerate(saved_mols):
                conf_label = f"{self.name}_filtered_conf_{i}"
                charge, mult = resolve_charge_mult(mol=mol)
                freq_result = self._calculate_frequencies(mol, conf_label, charge, mult)
                if freq_result is not None:
                    freq_result["sdf_file"] = str(output_sdf)
                    freq_result["sdf_record"] = i + 1
                    freq_results.append(freq_result)
            self._write_frequencies_report(freq_results)

        self.args.log.write(
            f"\no  {final_count} conformer(s) written to "
            f"{self.cmin_folder / (self.name + self.args.output)}"
        )
        return final_count > 0


# ------EXTRA THINGS------
# List of transition metals for detection
    TRANSITION_METALS = {
        'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
        'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
        'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg'
    }

    def _apply_automatic_metal_constraints(self, mol, current_dist_constraints):
        """
        Creates haptic constraints from explicit AQME_HAPTIC_GROUPS metadata
        without modifying the persistent self.args object.
        """
        # 1. Ensure map numbers are set from SDF properties if missing
        for atom in mol.GetAtoms():
            if atom.GetAtomMapNum() == 0:
                if atom.HasProp('molAtomMapNumber'):
                    atom.SetAtomMapNum(int(atom.GetProp('molAtomMapNumber')))

        # 2. Create a local copy of the constraints for THIS molecule only
        total_dist = [list(c) for c in current_dist_constraints]
        
        haptic_groups = {}
        mapping = atom_map_to_index(mol)
        if mol.HasProp("AQME_HAPTIC_GROUPS"):
            for label, prefix, offset in json.loads(mol.GetProp("AQME_HAPTIC_GROUPS")):
                if label not in mapping:
                    raise ValueError(f"Haptic atom-map label {label} is missing")
                atom = mol.GetAtomWithIdx(mapping[label])
                atom.SetIntProp("AQME_HAPTIC_GROUP", int(prefix))
                atom.SetIntProp("AQME_HAPTIC_OFFSET", int(offset))
        for atom in mol.GetAtoms():
            if atom.HasProp("AQME_HAPTIC_GROUP"):
                prefix = atom.GetIntProp("AQME_HAPTIC_GROUP")
                haptic_groups.setdefault(prefix, []).append(atom)

        if not haptic_groups:
            return total_dist

        # 3. Process each ring group independently
        for prefix, atoms in haptic_groups.items():
            ring_size = len(atoms)
            # Standard distances: 2.1 A (Cp) or 2.25 A (Benzene)
            dist_val = 2.1 if ring_size == 5 else 2.25
            
            ring_pos = np.mean([mol.GetConformer().GetAtomPosition(a.GetIdx()) for a in atoms], axis=0)
            closest_metal = None
            min_dist = float('inf')
            
            for atom in mol.GetAtoms():
                if atom.GetSymbol() in self.TRANSITION_METALS:
                    metal_pos = mol.GetConformer().GetAtomPosition(atom.GetIdx())
                    dist = np.linalg.norm(ring_pos - metal_pos)
                    if dist < min_dist:
                        min_dist = dist
                        closest_metal = atom

            if closest_metal is None:
                continue

            # Ensure the metal has a map number below 1000
            metal_map = closest_metal.GetAtomMapNum()
            if metal_map == 0:
                existing_maps = [a.GetAtomMapNum() for a in mol.GetAtoms() if a.GetAtomMapNum() > 0]
                metal_map = max(existing_maps) + 1 if existing_maps else 1
                closest_metal.SetAtomMapNum(metal_map)

            # Target atoms 1, 3, and 5 of the ring
            target_maps = [a.GetAtomMapNum() for a in atoms if a.GetIntProp("AQME_HAPTIC_OFFSET") in (0, 2, 4)]
            for t_map in target_maps:
                if any(a.GetAtomMapNum() == t_map for a in atoms):
                    total_dist.append([t_map, metal_map, dist_val])

            self.args.log.write(f"\n   o  Group {prefix}: Applying {ring_size}-member ring constraints ({dist_val} A).")

        refresh_atom_map_metadata(mol)
        return total_dist
