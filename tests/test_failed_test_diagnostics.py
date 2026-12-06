"""Failed isolated calculations must leave reviewable logs outside the source."""

import importlib.util
from pathlib import Path
import subprocess
from types import SimpleNamespace

from aqme.csearch.crest import _log_crest_failure


def launcher():
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'run_tests.py'
    spec = importlib.util.spec_from_file_location('diagnostic_launcher', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_failed_run_keeps_generated_logs_and_valid_junit_directory(tmp_path):
    source = tmp_path / 'source'
    tests = source / 'tests'
    tests.mkdir(parents=True)
    (source / 'aqme').mkdir()
    fixture = tests / 'unchanged.log'
    fixture.write_text('fixture, not a generated diagnostic')
    (tests / 'test_failure.py').write_text(
        "from pathlib import Path\ndef test_native_failure():\n"
        "    Path('crest.out').write_text('native error: invalid input')\n"
        "    Path('initial.xyz').write_text('1\\n\\nH 0 0 0\\n')\n"
        "    assert False, 'deliberate native failure'\n"
    )
    artifacts = tmp_path / 'artifacts'
    assert launcher().run(['-q'], artifacts, project_root=source) == 1
    assert (artifacts / 'failure-logs' / 'crest.out').read_text() == 'native error: invalid input'
    assert (artifacts / 'failure-logs' / 'initial.xyz').exists()
    assert not (artifacts / 'failure-logs' / 'tests' / 'unchanged.log').exists()
    assert not (source / 'crest.out').exists()
    assert (artifacts / 'test-results' / 'junit.xml').read_bytes() == (artifacts / 'junit.xml').read_bytes()
    assert not (artifacts / 'test-results' / 'coverage.xml').exists()


def test_large_diagnostics_keep_only_the_tail(tmp_path):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    log = workspace / 'large.out'
    log.write_bytes(b'a' * (3 * 1024 * 1024) + b'error at end')
    artifacts = tmp_path / 'artifacts'
    launcher().save_failure_diagnostics(workspace, artifacts, {})
    kept = artifacts / 'failure-logs' / 'large.out'
    assert kept.stat().st_size == 2 * 1024 * 1024
    assert kept.read_bytes().endswith(b'error at end')


def test_crest_failure_includes_native_error_and_exit_status(tmp_path):
    output = tmp_path / 'crest.out'
    output.write_text('header\n' * 40 + 'ERROR: failed to read coordinates\n')
    messages = []
    error = subprocess.CalledProcessError(2, ['crest', 'input.xyz'])
    _log_crest_failure(SimpleNamespace(write=messages.append), output, error)
    text = '\n'.join(messages)
    assert 'exit code 2' in text
    assert 'ERROR: failed to read coordinates' in text
    assert text.count('header') < 40
