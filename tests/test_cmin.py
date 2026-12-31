#!/usr/bin/env python

######################################################.
# 		        Testing with pytest: 	             #
#                   CMIN module                      #
######################################################.

import os
import glob
import sys
import types
from pathlib import Path

import pytest
import rdkit
import shutil

from aqme.cmin import cmin, normalize_cmin_backend

# Mapeo de rutas relativas a la ubicación del archivo del test
tests_dir = os.path.dirname(os.path.abspath(__file__))
w_dir_main = os.path.dirname(tests_dir) # Raíz del repositorio (aqme)

cmin_methods_dir = os.path.join(tests_dir, "cmin_methods")
cmin_empty_dir = os.path.join(tests_dir, "cmin_empty")
cmin_ts_dir = os.path.join(tests_dir, "cmin_TS")

if not os.path.exists(cmin_methods_dir):
    os.mkdir(cmin_methods_dir)


def _repo_path(*parts):
    return Path(w_dir_main).joinpath(*parts)


def _copy_fixture_to_local(source_relative, target_relative):
    source = Path(w_dir_main) / source_relative
    target = _repo_path(*target_relative)
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return target


def _write_sdf_without_properties(source_relative, target_relative):
    source = Path(w_dir_main) / source_relative
    lines = source.read_text(encoding="utf-8").splitlines()
    end_idx = next(i for i, line in enumerate(lines) if line.strip() == "M  END")
    target = _repo_path(*target_relative)
    target.write_text("\n".join(lines[: end_idx + 1]) + "\n$$$$\n", encoding="utf-8")
    return target


def _read_first_mol_properties(sdf_path):
    mols = rdkit.Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    return next(mol for mol in mols if mol is not None)


class _FakeAtoms:
    def __init__(self, mol, energy=0.0):
        self._positions = mol.GetConformer().GetPositions()
        self._symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        self._energy = energy
        self.calc = object()

    def get_positions(self):
        return self._positions

    def get_potential_energy(self):
        return self._energy

    def get_chemical_symbols(self):
        return self._symbols


def _make_fake_famex(monkeypatch, explorer_calls):
    fake_famex = types.ModuleType("famex")
    fake_analysis = types.ModuleType("famex.analysis")
    fake_frequency = types.ModuleType("famex.analysis.frequency")
    fake_frequency.FrequencyAnalysis = object

    class FakeExplorer:
        def __init__(
            self,
            atoms,
            backend,
            target,
            strategy,
            default_charge,
            default_spin,
            constraints=None,
            verbose=0,
        ):
            explorer_calls.append(
                {
                    "backend": backend,
                    "target": target,
                    "charge": default_charge,
                    "spin": default_spin,
                    "constraints": constraints,
                    "strategy": strategy,
                }
            )
            self.atoms = atoms

        def run(self, fmax=None, steps=None):
            return {"optimized_atoms": self.atoms, "converged": True}

    fake_famex.Explorer = FakeExplorer
    fake_analysis.frequency = fake_frequency
    fake_famex.analysis = fake_analysis
    monkeypatch.setitem(sys.modules, "famex", fake_famex)
    monkeypatch.setitem(sys.modules, "famex.analysis", fake_analysis)
    monkeypatch.setitem(sys.modules, "famex.analysis.frequency", fake_frequency)
    # Backend imports are tested separately; these tests use fake calculators.
    monkeypatch.setattr(cmin, "_validate_backend_dependencies", lambda self: None)
    # Exercise CMIN's direct TBLITE dispatch with the same result/failure fake.
    # The real independence and geometry contracts are checked separately.
    def fake_tblite_optimize(atoms, charge, mult, constraints, target, fmax, steps):
        explorer = fake_famex.Explorer(
            atoms=atoms, backend="tblite", target=target, strategy="local",
            default_charge=charge, default_spin=mult, constraints=constraints, verbose=0,
        )
        return explorer.run(fmax=fmax, steps=steps)

    monkeypatch.setattr("aqme.tblite_backend.optimize", fake_tblite_optimize)
    return fake_famex


def _fake_optimize_success(self, mol, conf_name, charge, mult, constraints=None):
    return mol, 0.0, True


def _fake_frequency_result(conf_label, symbols):
    return {
        "conf_label": conf_label,
        "frequencies": [-123.4, 25.0, 80.1],
        "n_negative": 1,
        "imaginary_analysis": [
            {
                "frequency": -123.4,
                "top_atoms": [
                    {"atom_idx": 0, "symbol": symbols[0], "displacement": 1.0},
                    {"atom_idx": 4, "symbol": symbols[4], "displacement": 0.8},
                    {"atom_idx": 5, "symbol": symbols[5], "displacement": 0.7},
                ],
            }
        ],
    }


@pytest.mark.parametrize("nprocs", [1, 4])
@pytest.mark.parametrize(
    "program, missing_module, commands",
    [
        ("mace", "torch", ["pip install torch==2.15.0", "pip install mace-torch==0.3.17"]),
        ("mace", "mace.calculators", ["pip install torch==2.15.0", "pip install mace-torch==0.3.17"]),
        ("xtb", "tblite.ase", ["tblite"]),
        ("tblite", "tblite.ase", ["tblite"]),
        ("aimnet2", "torch", ["pip install torch==2.15.0"]),
        ("orb", "orb_models.forcefield.pretrained", ["orb-models>=0.7.0"]),
        ("orb", "orb_models.forcefield.inference.calculator", ["orb-models>=0.7.0"]),
        ("so3lr", "so3lr", ["https://github.com/general-molecular-simulations/so3lr.git"]),
        ("uma", "fairchem.core", ["fairchem-core>=2.25.0"]),
        ("mace", "ase", ["pip install ase"]),
    ],
)
def test_cmin_missing_dependencies_stop_before_any_conformers(
    tmp_path, monkeypatch, capsys, nprocs, program, missing_module, commands
):
    monkeypatch.chdir(tmp_path)
    # Reproduce a batch with 25 conformers in each of two input files.
    source = _repo_path("tests", "cmin_methods", "pentane_rdkit_methods_1conf.sdf")
    for name in ("first", "second"):
        (tmp_path / f"{name}.sdf").write_text(source.read_text() * 25)
    monkeypatch.setitem(sys.modules, "famex", types.ModuleType("famex"))
    imports = []

    def fake_import(module):
        imports.append(module)
        if module == missing_module:
            raise ModuleNotFoundError(f"No module named '{module}'", name=module)
        return types.ModuleType(module)

    def unexpected_work(*args, **kwargs):
        pytest.fail("CMIN started work before validating dependencies")

    monkeypatch.setattr("aqme.cmin.import_module", fake_import)
    monkeypatch.setattr(cmin, "_prepare_xyz_inputs", unexpected_work)
    monkeypatch.setattr(cmin, "_setup_output_directories", unexpected_work)
    monkeypatch.setattr(cmin, "_optimize_with_famex", unexpected_work)

    with pytest.raises(SystemExit) as exc:
        cmin(program=program, files=str(tmp_path / "*.sdf"), nprocs=nprocs)

    assert exc.value.code == 1
    output = capsys.readouterr().out
    log = (tmp_path / "CMIN_data.dat").read_text()
    for text in (output, log):
        assert text.count("x  Required dependencies for CMIN backend") == 1
        assert "FAMEX optimisation" not in text
        assert "\u274c" not in text
        for command in commands:
            assert command in text
    assert imports.count(missing_module) == 1
    assert not (tmp_path / "CMIN").exists()


@pytest.mark.parametrize(
    "platform, command",
    [
        ("win32", "conda install -c conda-forge tblite-python=0.8.0"),
        ("linux", "pip install tblite==0.8.0"),
        ("darwin", "pip install tblite==0.8.0"),
    ],
)
@pytest.mark.parametrize("program", ["xtb", "tblite"])
@pytest.mark.parametrize("error_type", [ModuleNotFoundError, ImportError, OSError])
def test_cmin_tblite_installation_guidance(monkeypatch, platform, command, error_type, program):
    messages = []
    finalized = []
    instance = cmin.__new__(cmin)
    instance.args = types.SimpleNamespace(
        program=program,
        log=types.SimpleNamespace(write=messages.append, finalize=lambda: finalized.append(True)),
    )

    def fake_import(module):
        if module == "tblite.ase":
            raise error_type("TBLITE native library could not be loaded")
        return types.ModuleType(module)

    monkeypatch.setattr("aqme.cmin.import_module", fake_import)
    monkeypatch.setattr(sys, "platform", platform)
    normalize_cmin_backend(instance.args)
    with pytest.raises(SystemExit):
        instance._validate_backend_dependencies()

    assert len(messages) == 1
    assert finalized == [True]
    assert command in messages[0]
    if platform == "win32":
        assert "no prebuilt Windows wheels" in messages[0]
        assert "pip install tblite" not in messages[0]


@pytest.mark.parametrize("program", ["xtb", "tblite"])
@pytest.mark.parametrize("nprocs", [1, 4])
@pytest.mark.parametrize("failure_stage", ["init", "run"])
@pytest.mark.fast
@pytest.mark.parametrize("error_kind", ["import", "runtime", "value", "chained"])
def test_cmin_lazy_tblite_dependency_error_stops_batch(
    tmp_path, monkeypatch, capsys, program, nprocs, failure_stage, error_kind
):
    monkeypatch.chdir(tmp_path)
    source = _repo_path("tests", "cmin_methods", "pentane_rdkit_methods_1conf.sdf")
    for name in ("first", "second"):
        (tmp_path / f"{name}.sdf").write_text(source.read_text() * 25)
    fake_famex = _make_fake_famex(monkeypatch, [])
    calls = []

    def fail_dependency():
        # Match the user's FAMEX diagnostic, including its embedded pip hint.
        message = (
            "Failed to load tblite model 'GFN2-xTB': missing required dependencies. "
            "Error: TBLite is required for TBLite backend. Install with: pip install tblite"
        )
        if error_kind == "chained":
            try:
                raise ImportError("TBLite is not available")
            except ImportError as exc:
                raise RuntimeError("Backend initialization failed") from exc
        error_type = {"import": ImportError, "runtime": RuntimeError, "value": ValueError}[error_kind]
        raise error_type(message)

    class MissingTbliteExplorer:
        def __init__(self, **kwargs):
            calls.append(kwargs["backend"])
            if failure_stage == "init":
                fail_dependency()

        def run(self, **kwargs):
            fail_dependency()

    fake_famex.Explorer = MissingTbliteExplorer
    monkeypatch.setattr("aqme.cmin._build_ase_atoms", lambda mol, charge, mult: _FakeAtoms(mol))
    instances = []

    def remember_instance(self):
        instances.append(self)

    monkeypatch.setattr(cmin, "_log_famex_citation", remember_instance)
    with pytest.raises(SystemExit) as exc:
        cmin(program=program, files=str(tmp_path / "*.sdf"), nprocs=nprocs)

    assert exc.value.code == 1
    assert calls == ["tblite"]
    output = capsys.readouterr().out
    log = (tmp_path / "CMIN_data.dat").read_text()
    for text in (output, log):
        assert text.count("x  Required dependencies for CMIN backend") == 1
        assert text.count("TBLITE optimisation [tblite]") == 1
        assert "FAMEX optimisation failed" not in text
        assert "No conformers were successfully optimised" not in text
        assert "Time CMIN:" not in text
        assert "\u274c" not in text
        if sys.platform == "win32":
            assert "conda install -c conda-forge tblite-python=0.8.0" in text
            assert "pip install tblite" not in text
    assert instances[0].args.log.log.closed
    assert os.getcwd() == str(tmp_path)
    # Writers were closed, including on Windows, so partial outputs can be removed.
    for sdf in (tmp_path / "CMIN").rglob("*.sdf"):
        sdf.unlink()


def test_cmin_geometry_failure_still_processes_remaining_conformers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = _repo_path("tests", "cmin_methods", "pentane_rdkit_methods_1conf.sdf")
    sdf_path = tmp_path / "pentane.sdf"
    sdf_path.write_text(source.read_text() * 2)
    calls = []
    fake_famex = _make_fake_famex(monkeypatch, calls)
    original_run = fake_famex.Explorer.run

    def fail_first_run(self, **kwargs):
        if len(calls) == 1:
            raise RuntimeError("Geometry did not converge")
        return original_run(self, **kwargs)

    monkeypatch.setattr(fake_famex.Explorer, "run", fail_first_run)
    monkeypatch.setattr("aqme.cmin._build_ase_atoms", lambda mol, charge, mult: _FakeAtoms(mol))
    monkeypatch.setattr("aqme.cmin.conformer_filters", lambda self, ids, energies, mols: ids)
    cmin(program="tblite", files=str(sdf_path), nprocs=1)

    assert len(calls) == 2
    assert len(rdkit.Chem.SDMolSupplier(str(tmp_path / "CMIN" / "pentane_tblite.sdf"))) == 1


def test_cmin_tblite_does_not_require_ml_dependencies(monkeypatch):
    instance = cmin.__new__(cmin)
    instance.args = types.SimpleNamespace(program="tblite")

    def fake_import(module):
        if module not in {"ase", "tblite.ase"}:
            raise ModuleNotFoundError(f"No module named '{module}'", name=module)
        return types.ModuleType(module)

    monkeypatch.setattr("aqme.cmin.import_module", fake_import)
    instance._validate_backend_dependencies()


# tests for invalid input handling
@pytest.mark.parametrize(
    "program",
    ["invalid_method"],
)
def test_cmin_invalid_backend_raises_system_exit(monkeypatch, capsys, program):
    monkeypatch.chdir(cmin_methods_dir)
    sdf_path = _repo_path("tests", "cmin_methods", "pentane_rdkit_methods.sdf")

    with pytest.raises(SystemExit):
        cmin(program=program, files=str(sdf_path))

    captured = capsys.readouterr()
    assert "not supported" in captured.out


@pytest.mark.parametrize("extension", [".mol2", ".pdb"])
def test_cmin_rejects_non_sdf_extensions(monkeypatch, capsys, extension):
    monkeypatch.chdir(cmin_methods_dir)
    input_file = _repo_path("tests", "cmin_methods", f"input{extension}")
    input_file.write_text("dummy", encoding="utf-8")
    _make_fake_famex(monkeypatch, [])

    with pytest.raises(SystemExit):
        cmin(program="xtb", files=str(input_file))

    captured = capsys.readouterr()
    assert "Only SDF input is supported" in captured.out
    input_file.unlink(missing_ok=True)


@pytest.mark.parametrize("target", ["unknown", "minimum", "ts-like"])
def test_cmin_rejects_invalid_target(monkeypatch, capsys, target):
    monkeypatch.chdir(cmin_methods_dir)
    sdf_path = _repo_path("tests", "cmin_methods", "pentane_rdkit_methods.sdf")

    with pytest.raises(SystemExit):
        cmin(program="xtb", files=str(sdf_path), target=target)

    captured = capsys.readouterr()
    assert "Invalid target value" in captured.out


# tests for charge and multiplicity handling
def test_cmin_reads_charge_and_mult_from_sdf(monkeypatch):
    monkeypatch.chdir(cmin_ts_dir)
    sdf_path = _repo_path("tests", "cmin_TS", "methyl_Cl_Br.sdf")
    explorer_calls = []
    _make_fake_famex(monkeypatch, explorer_calls)

    monkeypatch.setattr(
        "aqme.cmin._build_ase_atoms", lambda mol, charge, mult: _FakeAtoms(mol)
    )
    monkeypatch.setattr(
        "aqme.cmin.conformer_filters",
        lambda self, sorted_cids, cenergy, outmols: sorted_cids,
    )

    cmin(program="xtb", files=str(sdf_path))

    # the charge and mult of the SDF must reach FAMEX
    assert explorer_calls
    for call in explorer_calls:
        assert call["charge"] == -1
        assert call["spin"] == 1

    output_file = _repo_path("tests", "cmin_TS", "CMIN", "methyl_Cl_Br_xtb.sdf")
    assert output_file.exists()
    out_mol = _read_first_mol_properties(output_file)

    assert out_mol.GetProp("Real charge") == "-1"
    assert out_mol.GetProp("Mult") == "1"
    output_file.unlink(missing_ok=True)


def test_cmin_explicit_charge_and_mult_override_sdf(monkeypatch):
    monkeypatch.chdir(cmin_ts_dir)
    sdf_path = _repo_path("tests", "cmin_TS", "methyl_Cl_Br.sdf")
    explorer_calls = []
    _make_fake_famex(monkeypatch, explorer_calls)

    monkeypatch.setattr(
        "aqme.cmin._build_ase_atoms", lambda mol, charge, mult: _FakeAtoms(mol)
    )
    monkeypatch.setattr(
        "aqme.cmin.conformer_filters",
        lambda self, sorted_cids, cenergy, outmols: sorted_cids,
    )

    cmin(program="xtb", files=str(sdf_path), charge=2, mult=3)

    # FAMEX must receive the explicit charge and mult, not the ones of the SDF (-1 and 1)
    assert explorer_calls
    for call in explorer_calls:
        assert call["charge"] == 2
        assert call["spin"] == 3

    output_file = _repo_path("tests", "cmin_TS", "CMIN", "methyl_Cl_Br_xtb.sdf")
    assert output_file.exists()
    out_mol = _read_first_mol_properties(output_file)

    assert out_mol.GetProp("Real charge") == "2"
    assert out_mol.GetProp("Mult") == "3"
    output_file.unlink(missing_ok=True)


def test_cmin_defaults_charge_and_mult_when_missing(monkeypatch):
    monkeypatch.chdir(cmin_methods_dir)
    sdf_path = _write_sdf_without_properties(
        "tests/cmin_methods/pentane_rdkit_methods.sdf",
        ("tests", "cmin_methods", "pentane_no_charge_mult.sdf"),
    )
    _make_fake_famex(monkeypatch, [])

    monkeypatch.setattr("aqme.cmin.cmin._optimize_with_famex", _fake_optimize_success)
    monkeypatch.setattr(
        "aqme.cmin.conformer_filters",
        lambda self, sorted_cids, cenergy, outmols: sorted_cids,
    )

    cmin(program="xtb", files=str(sdf_path))

    output_file = _repo_path("tests", "cmin_methods", "CMIN", "pentane_no_charge_mult_xtb.sdf")
    assert output_file.exists()
    out_mol = _read_first_mol_properties(output_file)

    assert out_mol.GetProp("Real charge") == "0"
    assert out_mol.GetProp("Mult") == "1"
    output_file.unlink(missing_ok=True)
    sdf_path.unlink(missing_ok=True)


def test_cmin_accepts_xyz_and_assigns_default_charge_mult(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    xyz_path = tmp_path / "methane.xyz"
    xyz_path.write_text(
        "5\nmethane\n"
        "C 0.000 0.000 0.000\n"
        "H 0.629 0.629 0.629\n"
        "H -0.629 -0.629 0.629\n"
        "H -0.629 0.629 -0.629\n"
        "H 0.629 -0.629 -0.629\n",
        encoding="utf-8",
    )
    _make_fake_famex(monkeypatch, [])
    monkeypatch.setattr("aqme.cmin.cmin._optimize_with_famex", _fake_optimize_success)
    monkeypatch.setattr(
        "aqme.cmin.conformer_filters",
        lambda self, sorted_cids, cenergy, outmols: sorted_cids,
    )

    cmin(program="xtb", files=str(xyz_path))

    output_file = tmp_path / "CMIN" / "methane_xtb.sdf"
    assert output_file.exists()
    out_mol = _read_first_mol_properties(output_file)
    assert out_mol.GetProp("Real charge") == "0"
    assert out_mol.GetProp("Mult") == "1"


# tests for target handling and frequency output
@pytest.mark.parametrize(
    "target, expected_famex_target",
    [("minima", "minima"), ("ts", "ts")],
)
def test_cmin_forwards_target_to_famex(monkeypatch, target, expected_famex_target):
    monkeypatch.chdir(cmin_ts_dir)
    sdf_path = _repo_path("tests", "cmin_TS", "methyl_Cl_Br.sdf")

    explorer_calls = []
    _make_fake_famex(monkeypatch, explorer_calls)

    def fake_build_ase_atoms(mol, charge, mult):
        return _FakeAtoms(mol)

    monkeypatch.setattr("aqme.cmin._build_ase_atoms", fake_build_ase_atoms)
    monkeypatch.setattr(
        "aqme.cmin.conformer_filters",
        lambda self, sorted_cids, cenergy, outmols: sorted_cids,
    )

    cmin(program="tblite", files=str(sdf_path), target=target)

    assert explorer_calls
    assert explorer_calls[0]["target"] == expected_famex_target


def test_cmin_writes_frequencies_report_when_freq_enabled(monkeypatch):
    monkeypatch.chdir(cmin_ts_dir)
    sdf_path = _repo_path("tests", "cmin_TS", "methyl_Cl_Br.sdf")
    _make_fake_famex(monkeypatch, [])

    monkeypatch.setattr("aqme.cmin.cmin._optimize_with_famex", _fake_optimize_success)
    monkeypatch.setattr(
        "aqme.cmin.cmin._calculate_frequencies",
        lambda self, mol, conf_label, charge, mult: _fake_frequency_result(
            conf_label, [atom.GetSymbol() for atom in mol.GetAtoms()]
        ),
    )
    monkeypatch.setattr(
        "aqme.cmin.conformer_filters",
        lambda self, sorted_cids, cenergy, outmols: sorted_cids,
    )

    cmin(program="xtb", files=str(sdf_path), freq=True)

    freq_file = _repo_path("tests", "cmin_TS", "CMIN", "frecuencies.dat")
    assert freq_file.exists()
    assert "Negative frequencies: 1" in freq_file.read_text(encoding="utf-8")
    freq_file.unlink(missing_ok=True)


def test_cmin_ts_report_marks_negative_frequency_and_top_atoms(monkeypatch):
    monkeypatch.chdir(cmin_ts_dir)
    sdf_path = _repo_path("tests", "cmin_TS", "methyl_Cl_Br.sdf")
    _make_fake_famex(monkeypatch, [])

    monkeypatch.setattr("aqme.cmin.cmin._optimize_with_famex", _fake_optimize_success)
    monkeypatch.setattr(
        "aqme.cmin.cmin._calculate_frequencies",
        lambda self, mol, conf_label, charge, mult: {
            "conf_label": conf_label,
            "frequencies": [-215.4, 11.0, 34.0],
            "n_negative": 1,
            "imaginary_analysis": [
                {
                    "frequency": -215.4,
                    "top_atoms": [
                        {"atom_idx": 0, "symbol": "C", "displacement": 1.4},
                        {"atom_idx": 4, "symbol": "Br", "displacement": 1.1},
                        {"atom_idx": 5, "symbol": "Cl", "displacement": 0.9},
                    ],
                }
            ],
        },
    )
    monkeypatch.setattr(
        "aqme.cmin.conformer_filters",
        lambda self, sorted_cids, cenergy, outmols: sorted_cids,
    )

    cmin(program="xtb", files=str(sdf_path), target="ts", freq=True)

    freq_file = _repo_path("tests", "cmin_TS", "CMIN", "frecuencies.dat")
    assert freq_file.exists()
    report = freq_file.read_text(encoding="utf-8")
    assert "Target: ts" in report
    assert "TS frequency summary" in report
    assert "Imaginary frequency: -215.40 cm^-1" in report
    assert any(symbol in report for symbol in ["(C)", "(Br)", "(Cl)"])
    freq_file.unlink(missing_ok=True)


# Real (unmocked) FAMEX/tblite frequency calculation on an SN2 TS aggregate
# (Cl- + CH3Br, see tests/cmin_TS/mol_1.sdf): target="ts" must converge to a
# stationary point with exactly one imaginary frequency, dominated by the
# motion of the central carbon.
def test_cmin_sn2_ts_has_single_imaginary_frequency_dominated_by_carbon(monkeypatch):
    monkeypatch.chdir(cmin_ts_dir)
    sdf_path = _repo_path("tests", "cmin_TS", "mol_1.sdf")

    cmin(
        program="tblite",
        files=str(sdf_path),
        charge=-1,
        freq=True,
        target="ts",
        destination="CMIN_ts",
    )

    freq_file = _repo_path("tests", "cmin_TS", "CMIN_ts", "frecuencies.dat")
    assert freq_file.exists()
    report = freq_file.read_text(encoding="utf-8")

    assert "Negative frequencies: 1" in report
    assert "Imaginary frequency:" in report

    # the top moving atom of the imaginary mode must be the carbon
    top_atoms_block = report.split("Top moving atoms:")[1]
    first_atom_line = next(
        line for line in top_atoms_block.splitlines() if line.strip()
    )
    assert "(C)" in first_atom_line

    shutil.rmtree(_repo_path("tests", "cmin_TS", "CMIN_ts"), ignore_errors=True)


# tests of basic QME optimizations (xtb, mace, aimnet2)
@pytest.mark.parametrize(
    "path, program, sdf, output_nummols",
    [
        ("complete", "xtb", "pentane_rdkit_methods.sdf", 4),
        ("complete", "mace", "pentane_rdkit_methods_1conf.sdf", 1),
        ("complete", "aimnet2", "pentane_rdkit_methods_1conf.sdf", 1),
        ("partial", "xtb", "tests/cmin_methods/pentane_rdkit_methods.sdf", 4), 
        ("name", "xtb", "pentane_rdkit_methods.sdf", 4), 
    ],
)
def test_cmin_methods(
    path, program, sdf, output_nummols
):
    # runs the program with the different tests
    os.chdir(cmin_methods_dir)
    if path == 'complete':
        file_path = os.path.normpath(f'{cmin_methods_dir}/{sdf}')
        cmin(program=program, files=file_path)
        os.chdir(w_dir_main)
    elif path == 'partial':
        os.chdir(w_dir_main)
        file_path = os.path.normpath(sdf)
        cmin(program=program, files=file_path)
        os.chdir(cmin_methods_dir)
        sdf = 'pentane_rdkit_methods.sdf'
    elif path == 'name':
        os.chdir(cmin_methods_dir) 
        cmin(program=program, files=sdf)

    file = os.path.normpath(f'{cmin_methods_dir}/CMIN/{sdf.split(".")[0]}_{program}.sdf')
    file2 = os.path.normpath(f'{cmin_methods_dir}/CMIN/All_confs/{sdf.split(".")[0]}_{program}_all_confs.sdf')

    assert os.path.exists(file)
    assert os.path.exists(file2)

    mols = rdkit.Chem.SDMolSupplier(file, removeHs=False, sanitize=False)
    mols_all = rdkit.Chem.SDMolSupplier(file2, removeHs=False, sanitize=False)
    
    assert len(mols_all) == output_nummols
    assert 1 <= len(mols) <= len(mols_all)
    all_energies = {mol.GetProp('Energy') for mol in mols_all}
    assert all(mol is not None and mol.GetProp('Energy') in all_energies for mol in mols)

    # check that the optimizations work (different geometry than initial)
    outfile = open(file, "r")
    outlines = outfile.readlines()
    outfile.close()
    coords = ['2.5236','0.0073','0.1777']
    for coord in coords:
        assert coord not in outlines[4]

    # Force the release of the RDKit file handle for Windows
    del mols
    del mols_all
    os.chdir(w_dir_main)

# Test to check the application of constraints (distance, angle, and dihedral)
# CMIN is executed applying the three types of constraints supported by QME FixInternals
def test_cmin_constraints():
    os.chdir(cmin_methods_dir)
    sdf = "pentane_rdkit_methods.sdf"
    file_path = os.path.normpath(f'{cmin_methods_dir}/{sdf}')

    cmin(
        program="xtb",
        files=file_path,
        constraints_dist=[[0, 1, 1.54]],
        constraints_angle=[[0, 1, 2, 109.5]],
        constraints_dihedral=[[0, 1, 2, 3, 180.0]]
    )
    os.chdir(w_dir_main)

    file = os.path.normpath(f'{cmin_methods_dir}/CMIN/{sdf.split(".")[0]}_xtb.sdf')
    file2 = os.path.normpath(f'{cmin_methods_dir}/CMIN/All_confs/{sdf.split(".")[0]}_xtb_all_confs.sdf')

    assert os.path.exists(file)
    assert os.path.exists(file2)

@pytest.mark.parametrize(
    "test",
    [
        ("empty_values"),
    ],
)
def test_empty_values(
    test
):
    # runs the program with the different tests
    os.chdir(cmin_empty_dir)
    cmin(program='xtb', files=f'{cmin_empty_dir}/*.sdf')
    os.chdir(w_dir_main)

    file = os.path.normpath(f'{cmin_empty_dir}/CMIN/a_xtb.sdf')
    file2 = os.path.normpath(f'{cmin_empty_dir}/CMIN/All_confs/a_xtb_all_confs.sdf')
    file3 = os.path.normpath(f'{cmin_empty_dir}/CMIN/b_fail_xtb.sdf')
    file4 = os.path.normpath(f'{cmin_empty_dir}/CMIN/All_confs/b_fail_xtb_all_confs.sdf')
    file5 = os.path.normpath(f'{cmin_empty_dir}/CMIN/c_xtb.sdf')
    file6 = os.path.normpath(f'{cmin_empty_dir}/CMIN/All_confs/c_xtb_all_confs.sdf')

    assert os.path.exists(file)
    assert os.path.exists(file2)
    assert os.path.exists(file3)
    assert os.path.getsize(file3) == 0
    assert os.path.exists(file4)
    assert os.path.getsize(file4) == 0
    assert os.path.exists(file5)
    assert os.path.exists(file6)


@pytest.fixture(autouse=True, scope="module")
def cleanup_generated_files():
    yield

    for folder in [cmin_methods_dir, cmin_empty_dir, cmin_ts_dir]:
        cmin_out = os.path.join(folder, "CMIN")
        if os.path.exists(cmin_out):
            shutil.rmtree(cmin_out, ignore_errors=True)

        for dat_file in glob.glob(os.path.join(folder, "*.dat")):
            try:
                os.remove(dat_file)
            except OSError:
                pass

    os.chdir(w_dir_main)
