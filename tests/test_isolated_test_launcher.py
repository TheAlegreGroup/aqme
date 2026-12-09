"""The developer test launcher must never execute tests against source fixtures."""

import importlib.util
from pathlib import Path

import pytest


def launcher():
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_tests.py"
    spec = importlib.util.spec_from_file_location("aqme_test_launcher", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("fails", [False, True])
def test_launcher_isolates_outputs_and_propagates_pytest_status(tmp_path, fails):
    project = tmp_path / "source"
    tests = project / "tests"
    tests.mkdir(parents=True)
    (project / "aqme").mkdir()
    (project / "aqme" / "__init__.py").write_text("")
    test = tests / "test_example.py"
    test.write_text("from pathlib import Path\ndef test_output():\n    Path(__file__).with_suffix('.dat').write_text('generated')\n    assert " + str(not fails) + "\n")
    artifacts = tmp_path / "artifacts"
    code = launcher().run(["-q"], artifacts, project_root=project)
    assert code == int(fails)
    assert not test.with_suffix(".dat").exists()
    assert (artifacts / "junit.xml").exists()


def test_platform_fixture_paths_change_only_in_disposable_copy(tmp_path):
    project = tmp_path / "source"
    fixture = project / "tests" / "parameters.yaml"
    fixture.parent.mkdir(parents=True)
    fixture.write_text("w_dir_main: /root/project/tests\n")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    launcher().stage_workspace(project, workspace)
    assert "/root/project/tests" in fixture.read_text()
    assert f"{workspace.as_posix()}/tests" in (workspace / "tests" / "parameters.yaml").read_text()
