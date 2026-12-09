"""CI selection must be balanced, complete, deterministic and isolated."""

import importlib.util
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_balancing_keeps_every_test_once_and_preserves_execution_order():
    tool = load_tool("ci_bins")
    nodeids = [
        f"tests/test_csearch.py::test_csearch_methods[rdkit-smiles-{name}-False]"
        for name in ("rule_IrSP", "Ag_complex_crest", "Ag_metal_crest", "ethane")
    ] + [
        f"tests/test_csearch.py::test_csearch_crest_parameters[crest-C-{name}-True]"
        for name in ("methane", "methane_charged")
    ] + [f"tests/test_csearch.py::test_fast_{index}" for index in range(40)]
    others = ["tests/test_qcorr.py::test_first", "tests/test_new_module.py::test_new",
              "tests/test_qcorr.py::test_next"]
    nodeids += others
    bins = tool.assign_bins(nodeids)
    flattened = [nodeid for group in bins for nodeid in group]
    assert len(flattened) == len(set(flattened)) == len(nodeids)
    assert set(flattened) == set(nodeids)
    assert bins[2] == others
    for group in bins:
        assert group == sorted(group, key=nodeids.index)
    loads = [sum(tool.estimated_seconds(nodeid) for nodeid in group) for group in bins[:2]]
    assert max(loads) / min(loads) < 1.15
    reversed_bins = tool.assign_bins(list(reversed(nodeids)))
    assert [set(group) for group in bins] == [set(group) for group in reversed_bins]
    with pytest.raises(ValueError, match="Duplicate test IDs"):
        tool.assign_bins(nodeids + nodeids[:1])


def mini_project(tmp_path, fails):
    project = tmp_path / "source"
    (project / "tests").mkdir(parents=True)
    (project / "scripts").mkdir()
    shutil.copy2(SCRIPTS / "ci_bins.py", project / "scripts" / "ci_bins.py")
    (project / "tests" / "test_csearch.py").write_text(
        "import pytest\nfrom pathlib import Path\n"
        "@pytest.mark.parametrize('case', ['-rule_IrSP-', '-Ag_complex_crest-', '-Ag_metal_crest-', '-ethane-'])\n"
        "def test_csearch_methods(case):\n"
        "    Path('shared.dat').write_text(case)\n"
        f"    assert not ({fails!r} and case == '-Ag_complex_crest-')\n"
        "def test_future_csearch():\n    assert True\n",
        encoding="utf-8",
    )
    (project / "tests" / "test_future_module.py").write_text(
        "def test_future_module():\n    assert True\n", encoding="utf-8",
    )
    return project


@pytest.mark.parametrize("fails", [False, True])
def test_three_isolated_runs_execute_the_whole_suite_and_propagate_failures(tmp_path, fails):
    project = mini_project(tmp_path, fails)
    launcher = load_tool("run_tests")
    plans, codes = [], []
    for index in range(3):
        artifacts = tmp_path / f"bin-{index}"
        codes.append(launcher.run(["-q"], artifacts, project_root=project, ci_bin=index))
        plan = json.loads((artifacts / "ci-plan.json").read_text())
        plans.append(plan)
        report = ET.parse(artifacts / "test-results" / "junit.xml").getroot()
        assert len(report.findall('.//testcase')) == len(plan['nodeids'])
    collected = [nodeid for plan in plans for nodeid in plan["nodeids"]]
    assert len(collected) == len(set(collected)) == 6
    assert len({plan['collection_digest'] for plan in plans}) == 1
    assert all(plan['collected_count'] == 6 for plan in plans)
    assert all(nodeid.startswith('tests/test_future_module.py::') for nodeid in plans[2]['nodeids'])
    assert codes.count(1) == int(fails)
    assert all(code in (0, 1) for code in codes)
    assert not (project / 'shared.dat').exists()


def test_empty_bin_fails_without_falling_back_to_unfiltered_tests(tmp_path):
    project = mini_project(tmp_path, False)
    (project / "tests" / "test_csearch.py").unlink()
    artifacts = tmp_path / 'empty'
    code = load_tool('run_tests').run(['-q'], artifacts, project_root=project, ci_bin=0)
    assert code != 0
    assert not (artifacts / 'ci-plan.json').exists()
    report = ET.parse(artifacts / 'junit.xml').getroot()
    assert not any(case.get('name') == 'test_future_module' for case in report.findall('.//testcase'))


def test_invalid_bin_or_partial_tier_is_rejected_before_copying(tmp_path):
    launcher = load_tool('run_tests')
    for index, tier in [(3, 'all'), (-1, 'all'), (2, 'fast')]:
        with pytest.raises(ValueError, match='complete test tier'):
            launcher.run([], tmp_path / 'unused', ci_bin=index, tier=tier)
    assert not (tmp_path / 'unused').exists()
