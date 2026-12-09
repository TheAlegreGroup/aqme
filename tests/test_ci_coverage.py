"""Merged coverage must represent every test bin and retain all measured arcs."""

import importlib
import importlib.util
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from coverage import Coverage, CoverageData
import pytest


def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('ci_bins'), importlib.import_module('combine_ci_coverage')


def plans(data_dir, bin_tool):
    data_dir.mkdir()
    nodeids = ['tests/test_first.py::test_first', 'tests/test_next.py::test_next', 'tests/test_last.py::test_last']
    for index in range(3):
        plan = {'bin': index, 'total_bins': 3, 'collected_count': 3,
                'collection_digest': bin_tool.collection_digest(nodeids), 'nodeids': nodeids[index:index + 1]}
        (data_dir / f'plan-{index}.json').write_text(json.dumps(plan))
        (data_dir / f'.coverage.bin-{index}').write_bytes(b'placeholder')


@pytest.mark.parametrize('problem', ['missing', 'duplicate', 'omitted', 'different', 'empty', 'wrong_index'])
def test_incomplete_or_inconsistent_bins_cannot_produce_a_coverage_report(tmp_path, monkeypatch, problem):
    bin_tool, merger = tools(monkeypatch)
    data_dir = tmp_path / 'coverage-data'
    plans(data_dir, bin_tool)
    path = data_dir / 'plan-1.json'
    plan = json.loads(path.read_text())
    if problem == 'missing':
        (data_dir / '.coverage.bin-2').unlink()
    elif problem == 'duplicate':
        plan['nodeids'] = ['tests/test_first.py::test_first']
    elif problem == 'omitted':
        plan['nodeids'] = ['tests/test_unknown.py::test_unknown']
    elif problem == 'different':
        plan['collection_digest'] = 'different-suite'
    elif problem == 'empty':
        plan['nodeids'] = []
    elif problem == 'wrong_index':
        plan['bin'] = 0
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        merger.combine(data_dir, tmp_path / 'output' / 'coverage.xml')
    assert not (tmp_path / 'output').exists()


@pytest.mark.parametrize('line_only', [False, True])
def test_combination_preserves_the_union_of_branches_from_all_bins(tmp_path, monkeypatch, line_only):
    bin_tool, merger = tools(monkeypatch)
    project = tmp_path / 'project'
    package = project / 'aqme'
    package.mkdir(parents=True)
    source = package / 'toy.py'
    text = 'def choose(value):\n    if value == 0:\n        return 10\n    if value == 1:\n        return 20\n    return 30\n'
    source.write_text(text)
    monkeypatch.chdir(project)
    data_dir = tmp_path / 'coverage-data'
    plans(data_dir, bin_tool)
    all_arcs = set()
    source_key = str(Path('aqme') / 'toy.py')
    outer_measurement = Coverage.current()
    for index in range(3):
        filename = data_dir / f'.coverage.bin-{index}'
        filename.unlink()
        measurement = Coverage(config_file=False, data_file=str(filename), source=['aqme'], branch=not (line_only and index == 1))
        measurement.config.relative_files = True
        measurement.start()
        try:
            namespace = {'__name__': 'aqme.toy', '__file__': str(source)}
            exec(compile(text, str(source), 'exec'), namespace)
            assert namespace['choose'](index) == (index + 1) * 10
        finally:
            measurement.stop()
            measurement.save()
        assert Coverage.current() is outer_measurement
        data = CoverageData(basename=str(filename))
        data.read()
        assert data.measured_files() == {source_key}
        all_arcs.update(data.arcs(source_key) or [])
    report = tmp_path / 'report' / 'coverage.xml'
    if line_only:
        with pytest.raises(ValueError, match='branch coverage'):
            merger.combine(data_dir, report)
        assert not report.exists()
    else:
        merger.combine(data_dir, report)
        combined = CoverageData(basename=str(report.parent / '.coverage'))
        combined.read()
        assert combined.measured_files() == {source_key}
        assert set(combined.arcs(source_key)) == all_arcs
        assert len(all_arcs) > 5
        root = ET.parse(report).getroot()
        assert float(root.get('branch-rate')) == 1.0
        assert all((data_dir / f'.coverage.bin-{index}').exists() for index in range(3))


def test_isolated_aqme_measurements_merge_after_private_sources_are_removed(tmp_path, monkeypatch):
    bin_tool, merger = tools(monkeypatch)
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('ci_coverage_launcher', root / 'scripts' / 'run_tests.py')
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    project = tmp_path / 'source'
    project.mkdir()
    shutil.copytree(root / 'aqme', project / 'aqme', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(root / 'scripts', project / 'scripts', ignore=shutil.ignore_patterns('__pycache__'))
    tests = project / 'tests'
    tests.mkdir()
    (tests / 'test_csearch.py').write_text(
        'from aqme.argument_parser import set_options\n'
        'def test_first():\n    assert set_options({"seed": 7}).seed == 7\n'
        'def test_second():\n    assert set_options({"nprocs": 3}).nprocs == 3\n'
    )
    (tests / 'test_other.py').write_text(
        'from aqme.argument_parser import set_options\n'
        'def test_other():\n    assert set_options({"seed": 9}).seed == 9\n'
    )
    data_dir = tmp_path / 'measurements'
    data_dir.mkdir()
    monkeypatch.setenv('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1')
    for index in range(3):
        artifacts = tmp_path / f'measured-{index}'
        assert launcher.run(['-q', '-p', 'pytest_cov.plugin', '--cov=aqme', '--cov-branch'],
                            artifacts, project_root=project, ci_bin=index) == 0
        shutil.copyfile(artifacts / '.coverage', data_dir / f'.coverage.bin-{index}')
        shutil.copyfile(artifacts / 'ci-plan.json', data_dir / f'plan-{index}.json')
    # Each launch has deleted its execution copy. Report against the checkout.
    monkeypatch.chdir(root)
    report = tmp_path / 'combined' / 'coverage.xml'
    merger.combine(data_dir, report)
    combined = CoverageData(basename=str(report.parent / '.coverage'))
    combined.read()
    measured = {Path(path).as_posix() for path in combined.measured_files()}
    assert 'aqme/argument_parser.py' in measured
    assert ET.parse(report).getroot().find('.//class[@name="argument_parser.py"]') is not None
