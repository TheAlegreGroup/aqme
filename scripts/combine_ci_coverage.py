"""Validate complete CI bin coverage before combining branch measurements."""

import argparse
import json
from pathlib import Path

from ci_bins import TOTAL_BINS, collection_digest


def validate_bins(data_dir):
    data_dir = Path(data_dir)
    plans, data_files = [], []
    for index in range(TOTAL_BINS):
        manifest = data_dir / f"plan-{index}.json"
        data_file = data_dir / f".coverage.bin-{index}"
        if not manifest.is_file() or not data_file.is_file() or data_file.stat().st_size == 0:
            raise ValueError(f"Missing CI plan or coverage data for bin {index}")
        plan = json.loads(manifest.read_text(encoding="utf-8"))
        if plan.get("bin") != index or plan.get("total_bins") != TOTAL_BINS or not plan.get("nodeids"):
            raise ValueError(f"Invalid or empty CI plan for bin {index}")
        plans.append(plan)
        data_files.append(str(data_file))
    if len({(plan["collected_count"], plan["collection_digest"]) for plan in plans}) != 1:
        raise ValueError("CI bins collected different test suites")
    nodeids = [nodeid for plan in plans for nodeid in plan["nodeids"]]
    if len(nodeids) != len(set(nodeids)):
        raise ValueError("Some tests were assigned to more than one CI bin")
    if len(nodeids) != plans[0]["collected_count"] or collection_digest(nodeids) != plans[0]["collection_digest"]:
        raise ValueError("CI bins omitted tests from the collected suite")
    return data_files


def combine(data_dir, report):
    from coverage import Coverage, CoverageData

    data_files = validate_bins(data_dir)
    for path in data_files:
        data = CoverageData(basename=path)
        data.read()
        if not data.has_arcs() or not data.measured_files():
            raise ValueError(f"CI bin did not record branch coverage: {path}")
    report = Path(report).resolve()
    report.parent.mkdir(parents=True, exist_ok=True)
    coverage = Coverage(config_file=False, data_file=str(report.parent / ".coverage"), branch=True)
    coverage.config.relative_files = True
    coverage.config.source = ["aqme"]
    coverage.combine(data_paths=data_files, strict=True, keep=True)
    coverage.save()
    coverage.xml_report(outfile=str(report))
    print(f"Combined all {TOTAL_BINS} CI bins into {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        combine(args.data_dir, args.report)
    except (ValueError, KeyError) as exc:
        parser.exit(1, f"Cannot combine CI coverage: {exc}\n")


if __name__ == "__main__":
    main()
