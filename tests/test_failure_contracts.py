"""Command failures must be visible to callers and command-line automation."""

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from aqme.argument_parser import set_options
from aqme.csearch import csearch
from aqme.utils import blocking_wrapper, check_version, run_command


def test_run_command_checks_exit_code_and_preserves_both_output_streams(tmp_path):
    output = tmp_path / "command.out"
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_command([sys.executable, "-c", "import sys; print('stdout'); print('stderr',file=sys.stderr); sys.exit(7)"], output)
    assert error.value.returncode == 7
    assert "stdout" in output.read_text() and "stderr" in output.read_text()


def test_successful_command_returns_completed_process(tmp_path):
    assert run_command([sys.executable, "-c", "print('ok')"], tmp_path / "success.out").returncode == 0


def test_blocking_wrapper_does_not_ignore_child_failure():
    child = subprocess.Popen([sys.executable, "-c", "raise SystemExit(9)"])
    with pytest.raises(subprocess.CalledProcessError) as error:
        blocking_wrapper(lambda: [child])
    assert error.value.returncode == 9
    assert child.poll() == 9


def test_version_probe_runs_once_without_shell_redirection_or_temporary_files(tmp_path, monkeypatch):
    module = importlib.import_module("aqme.utils")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["check"] is True
        return SimpleNamespace(stdout="* xtb version 6.8.0\n", stderr="")

    monkeypatch.setattr(module.subprocess, "run", run)
    obj = SimpleNamespace(args=SimpleNamespace(initial_dir=tmp_path, log=SimpleNamespace(write=lambda message: None)))
    check_version(obj, "xTB", "xtb version", "6.8.0", 3, "install xTB")
    assert calls == [["xtb", "--version"]]
    assert not list(tmp_path.iterdir())


def test_failed_dependency_probe_exits_with_failure_status(monkeypatch):
    module = importlib.import_module("aqme.utils")

    def fail(command, **kwargs):
        assert kwargs["check"] is True
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(module.subprocess, "run", fail)
    obj = SimpleNamespace(args=SimpleNamespace(log=SimpleNamespace(write=lambda message: None, finalize=lambda: None)))
    with pytest.raises(SystemExit) as error:
        module._check_openbabel(obj)
    assert error.value.code == 1


def test_csearch_worker_exception_marks_run_as_failed(monkeypatch):
    obj = csearch.__new__(csearch)
    obj.success = True
    obj.args = SimpleNamespace(nprocs=2, log=SimpleNamespace(write=lambda message: None))

    def fail(*args):
        raise RuntimeError("worker failed")

    monkeypatch.setattr(obj, "compute_confs", fail)
    obj._run_parallel_jobs([("C", "mol")], SimpleNamespace(next=lambda: None))
    assert obj.success is False


def test_cli_dispatch_propagates_reported_module_failure(monkeypatch):
    module = importlib.import_module("aqme.aqme")
    monkeypatch.setattr(module, "command_line_args", lambda: set_options({"cmin": True}))
    monkeypatch.setattr(module, "cmin", lambda **kwargs: SimpleNamespace(success=False))
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 1


@pytest.mark.parametrize("arguments,expected", [(["--help"], 0), ([], 1), (["--unknown-option"], 1), (["--qprep", "--files", "missing.sdf", "--program", "gaussian"], 1)])
def test_real_cli_exit_codes(tmp_path, arguments, expected):
    # Keep all logs outside the source checkout while importing this test copy.
    env = dict(os.environ)
    source = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run([sys.executable, "-m", "aqme", *arguments], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == expected, result.stdout + result.stderr


def test_successful_real_cli_csearch_exits_zero(tmp_path):
    env = dict(os.environ)
    source = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run([sys.executable, "-m", "aqme", "--csearch", "--smi", "C", "--name", "methane", "--sample", "1", "--auto_sample", "False", "--nprocs", "1"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "CSEARCH" / "methane_rdkit.sdf").exists()


def test_invalid_smiles_real_cli_csearch_gives_clear_message(tmp_path):
    env = dict(os.environ)
    source = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run([sys.executable, "-m", "aqme", "--csearch", "--smi", "C1CC", "--name", "bad", "--sample", "1", "--auto_sample", "False", "--nprocs", "1"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert "Invalid SMILES string (C1CC)" in (tmp_path / "CSEARCH_data.dat").read_text()


@pytest.mark.parametrize("header,expected,message", [
    ("SMILES,Code_Name", 0, None),
    ("SMILES,NAME", 0, None),
    ("SMILES,code_name,Name", 1, "There are 2 valid columns for the names of the molecules (code_name, Name)"),
    ("SMILES,molecule", 1, "must contain a column with the names of the molecules"),
])
def test_real_cli_csearch_csv_name_column(tmp_path, header, expected, message):
    env = dict(os.environ)
    source = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    rows = "C,methane,Methane" if header.count(",") == 2 else "C,methane"
    (tmp_path / "mols.csv").write_text(f"{header}\n{rows}\n")
    result = subprocess.run([sys.executable, "-m", "aqme", "--csearch", "--input", "mols.csv", "--sample", "1", "--auto_sample", "False", "--nprocs", "1"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == expected, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    if message is None:
        assert (tmp_path / "CSEARCH" / "methane_rdkit.sdf").exists()
    else:
        assert message in (tmp_path / "CSEARCH_data.dat").read_text()
