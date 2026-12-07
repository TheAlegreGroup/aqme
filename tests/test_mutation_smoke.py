"""CI's mutation probes must remain applicable after backend refactoring."""

import ast
import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.fast


def test_mutation_probes_match_current_sources_and_regression_tests(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    spec = importlib.util.spec_from_file_location("aqme_mutation_smoke", root / "scripts/mutation_smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, relative, before, after, target in module.MUTATIONS:
        source = (root / relative).read_text(encoding="utf-8")
        assert source.count(before) == 1, f"Stale mutation {name}: {relative}"
        assert before != after
        test_file, test_name = target.split("::")
        tree = ast.parse((root / test_file).read_text(encoding="utf-8"))
        assert any(isinstance(node, ast.FunctionDef) and node.name == test_name for node in tree.body), name
