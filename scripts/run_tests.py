"""Run repository tests in a disposable checkout, with artifacts outside it."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


DIAGNOSTIC_SUFFIXES = {".out", ".log", ".dat", ".xyz", ".inp"}


def diagnostic_snapshot(workspace):
    snapshot = {}
    for path in workspace.rglob('*'):
        try:
            if path.is_file() and path.suffix.lower() in DIAGNOSTIC_SUFFIXES:
                stat = path.stat()
                snapshot[path.relative_to(workspace)] = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            continue
    return snapshot


def save_failure_diagnostics(workspace, artifacts, before):
    """Keep changed calculation logs and inputs before removing a failed run."""
    for relative, signature in diagnostic_snapshot(workspace).items():
        if before.get(relative) == signature:
            continue
        source = workspace / relative
        target = artifacts / 'failure-logs' / relative
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open('rb') as handle:
                # Tail large trajectories/logs so CI artifacts remain bounded.
                handle.seek(max(0, source.stat().st_size - 2 * 1024 * 1024))
                target.write_bytes(handle.read())
        except OSError as exc:
            print(f"Could not preserve diagnostic {relative}: {exc}")


def stage_workspace(project_root, workspace):
    for folder in ("aqme", "tests", "Example_workflows", "scripts", "environment"):
        source = project_root / folder
        if source.exists():
            shutil.copytree(source, workspace / folder, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    for name in ("setup.cfg", "pyproject.toml", "setup.py"):
        if (project_root / name).exists():
            shutil.copy2(project_root / name, workspace / name)
    # Legacy YAML fixtures refer to CircleCI's former fixed checkout location.
    # Rewrite only the disposable copies, using the actual platform path.
    for folder in ("tests", "Example_workflows"):
        if not (workspace / folder).exists():
            continue
        for path in (workspace / folder).rglob("*"):
            if path.suffix.lower() in {".yaml", ".yml"}:
                text = path.read_text(encoding="utf-8")
                if "/root/project" in text:
                    path.write_text(text.replace("/root/project", workspace.as_posix()), encoding="utf-8")


def run(pytest_args, artifacts, project_root=None, tier="all", ci_bin=None):
    if ci_bin is not None and (ci_bin not in range(3) or tier != "all"):
        raise ValueError("CI bins require an index from 0 to 2 and the complete test tier")
    project_root = Path(project_root or Path(__file__).resolve().parents[1])
    artifacts = Path(artifacts).resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aqme-pytest-") as temporary:
        workspace = Path(temporary)
        stage_workspace(project_root, workspace)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env["PYTHONPATH"] = str(workspace) + os.pathsep + env.get("PYTHONPATH", "")
        if ci_bin is not None:
            env["PYTHONPATH"] = str(workspace / "scripts") + os.pathsep + env["PYTHONPATH"]
        env["COVERAGE_FILE"] = str(artifacts / ".coverage")
        # Relative coverage paths remain valid after the temporary checkout is removed.
        coverage_config = workspace / ".coveragerc"
        coverage_config.write_text("[run]\nrelative_files = True\nsource = aqme\n", encoding="utf-8")
        before = diagnostic_snapshot(workspace)
        junit_report = artifacts / 'junit.xml'
        junit_report.unlink(missing_ok=True)
        command = [sys.executable, "-m", "pytest", "-o", f"cache_dir={workspace / '.pytest_cache'}",
                   "--basetemp", str(workspace / "pytest-tmp"),
                   f"--junitxml={artifacts / 'junit.xml'}", *pytest_args]
        if ci_bin is not None:
            command += ["-p", "ci_bins", "--aqme-ci-bin", str(ci_bin),
                        "--aqme-ci-plan", str(artifacts / "ci-plan.json")]
        if tier != "all":
            command += ["-m", "fast" if tier == "fast" else "not fast"]
        if any(arg.startswith("--cov") for arg in pytest_args):
            command += [f"--cov-config={coverage_config}", f"--cov-report=xml:{artifacts / 'coverage.xml'}"]
        result = subprocess.run(command, cwd=workspace, env=env)
        if result.returncode:
            save_failure_diagnostics(workspace, artifacts, before)
        # CircleCI must receive only JUnit XML, separately from coverage.xml.
        if junit_report.exists():
            junit_dir = artifacts / 'test-results'
            junit_dir.mkdir(exist_ok=True)
            shutil.copy2(junit_report, junit_dir / 'junit.xml')
    print(f"Test artifacts: {artifacts}")
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--tier", choices=("all", "fast", "integration"), default="all")
    parser.add_argument("--ci-bin", type=int, choices=range(3), help="Run one of the three complete-suite CI bins (0, 1, 2)")
    args, pytest_args = parser.parse_known_args()
    artifacts = args.artifacts or Path(tempfile.mkdtemp(prefix="aqme-test-artifacts-"))
    return run(pytest_args, artifacts, tier=args.tier, ci_bin=args.ci_bin)


if __name__ == "__main__":
    raise SystemExit(main())
