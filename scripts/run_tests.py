"""Run repository tests in a disposable checkout, with artifacts outside it."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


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


def run(pytest_args, artifacts, project_root=None, tier="all"):
    project_root = Path(project_root or Path(__file__).resolve().parents[1])
    artifacts = Path(artifacts).resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aqme-pytest-") as temporary:
        workspace = Path(temporary)
        stage_workspace(project_root, workspace)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env["PYTHONPATH"] = str(workspace) + os.pathsep + env.get("PYTHONPATH", "")
        env["COVERAGE_FILE"] = str(artifacts / ".coverage")
        # Relative coverage paths remain valid after the temporary checkout is removed.
        coverage_config = workspace / ".coveragerc"
        coverage_config.write_text("[run]\nrelative_files = True\nsource = aqme\n", encoding="utf-8")
        command = [sys.executable, "-m", "pytest", "-o", f"cache_dir={workspace / '.pytest_cache'}",
                   "--basetemp", str(workspace / "pytest-tmp"),
                   f"--junitxml={artifacts / 'junit.xml'}", *pytest_args]
        if tier != "all":
            command += ["-m", "fast" if tier == "fast" else "not fast"]
        if any(arg.startswith("--cov") for arg in pytest_args):
            command += [f"--cov-config={coverage_config}", f"--cov-report=xml:{artifacts / 'coverage.xml'}"]
        result = subprocess.run(command, cwd=workspace, env=env)
    print(f"Test artifacts: {artifacts}")
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--tier", choices=("all", "fast", "integration"), default="all")
    args, pytest_args = parser.parse_known_args()
    artifacts = args.artifacts or Path(tempfile.mkdtemp(prefix="aqme-test-artifacts-"))
    return run(pytest_args, artifacts, tier=args.tier)


if __name__ == "__main__":
    raise SystemExit(main())
