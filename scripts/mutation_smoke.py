"""Check that short regressions detect representative faults in disposable code."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

from run_tests import stage_workspace

MUTATIONS = (
    ("shared_defaults", "aqme/argument_parser.py", "vars(options).update(deepcopy(var_dict))",
     "vars(options).update(var_dict)", "tests/test_option_isolation.py::test_default_lists_are_independent_across_calls"),
    ("unsorted_energy", "aqme/utils.py", "ranked = sorted(zip(energies, valid_mols), key=lambda item: item[0])",
     "ranked = list(zip(energies, valid_mols))", "tests/test_qprep_energy_selection.py::test_unsorted_records_are_selected_by_energy_with_stable_ties"),
)


def run(artifacts):
    started = time.perf_counter()
    project = Path(__file__).resolve().parents[1]
    artifacts = Path(artifacts).resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(prefix="aqme-mutations-") as temporary:
        workspace = Path(temporary)
        stage_workspace(project, workspace)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env["PYTHONPATH"] = str(workspace) + os.pathsep + env.get("PYTHONPATH", "")

        def check(name, targets):
            xml = artifacts / f"{name}.xml"
            command = [sys.executable, "-m", "pytest", "-q", "-o", f"cache_dir={workspace / 'cache'}",
                       "--basetemp", str(workspace / f"tmp-{name}"), f"--junitxml={xml}", *targets]
            with (artifacts / f"{name}.log").open("w", encoding="utf-8") as output:
                code = subprocess.run(command, cwd=workspace, env=env, stdout=output, stderr=subprocess.STDOUT).returncode
            data = ET.parse(xml).getroot() if xml.exists() else None
            failures = len(data.findall(".//failure")) if data is not None else 0
            errors = len(data.findall(".//error")) if data is not None else 1
            return code, failures, errors

        baseline = check("baseline", [mutation[-1] for mutation in MUTATIONS])
        if baseline != (0, 0, 0):
            print(f"Mutation baseline did not pass; inspect {artifacts / 'baseline.log'}")
            return 1
        for name, relative, before, after, target in MUTATIONS:
            source = workspace / relative
            original = source.read_bytes()
            text = original.decode("utf-8")
            if text.count(before) != 1:
                raise ValueError(f"Mutation {name} no longer matches exactly one source location")
            try:
                source.write_text(text.replace(before, after), encoding="utf-8")
                code, failures, errors = check(name, [target])
                killed = code == 1 and failures > 0 and errors == 0
                results.append({"mutation": name, "detected": killed})
                print(f"{name}: {'detected' if killed else 'NOT detected'}")
            finally:
                source.write_bytes(original)
    (artifacts / "mutation-results.json").write_text(json.dumps({"elapsed_seconds": time.perf_counter() - started, "results": results}, indent=2), encoding="utf-8")
    return 0 if all(item["detected"] for item in results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    raise SystemExit(run(parser.parse_args().artifacts))
