"""Assign CSEARCH to two balanced CI bins and keep the remaining suite together."""

import hashlib
import json
from pathlib import Path


TOTAL_BINS = 3
CSEARCH_FILE = "tests/test_csearch.py"
# Seconds from CircleCI pipeline 970. Match stable parameter labels so a
# corrected conformer-count expectation does not discard its timing estimate.
CSEARCH_TIMINGS = (
    ("test_csearch_methods[", "-rule_IrSP-", 47.89),
    ("test_csearch_methods[", "-Ag_complex_crest-", 33.28),
    ("test_csearch_methods[", "-Ag_metal_crest-", 32.54),
    ("test_csearch_crest_parameters[", "-methane_charged-", 24.48),
    ("test_csearch_methods[", "-ethane-", 16.18),
    ("test_csearch_crest_parameters[", "-methane-", 13.05),
    ("test_csearch_input_parameters[", "-Cu.csv-", 7.26),
)


def collection_digest(nodeids):
    return hashlib.sha256("\n".join(sorted(nodeids)).encode("utf-8")).hexdigest()


def estimated_seconds(nodeid):
    for function, label, seconds in CSEARCH_TIMINGS:
        if function in nodeid and label in nodeid:
            return seconds
    return 0.2


def assign_bins(nodeids):
    """Return every collected ID exactly once, in its original collection order."""
    if len(nodeids) != len(set(nodeids)):
        raise ValueError("Duplicate test IDs in CI collection")
    search = [nodeid for nodeid in nodeids if nodeid.split("::", 1)[0] == CSEARCH_FILE]
    search_ids = set(search)
    assignment = {nodeid: 2 for nodeid in nodeids if nodeid not in search_ids}
    loads = [0.0, 0.0]
    for nodeid in sorted(search, key=lambda value: (-estimated_seconds(value), value)):
        index = min(range(2), key=lambda candidate: (loads[candidate], candidate))
        assignment[nodeid] = index
        loads[index] += estimated_seconds(nodeid)
    return [[nodeid for nodeid in nodeids if assignment[nodeid] == index] for index in range(TOTAL_BINS)]


def pytest_addoption(parser):
    parser.addoption("--aqme-ci-bin", type=int, choices=range(TOTAL_BINS))
    parser.addoption("--aqme-ci-plan", type=Path)


def pytest_collection_modifyitems(config, items):
    import pytest

    index = config.getoption("aqme_ci_bin")
    if index is None:
        return
    nodeids = [item.nodeid for item in items]
    try:
        bins = assign_bins(nodeids)
    except ValueError as exc:
        raise pytest.UsageError(str(exc)) from exc
    if any(not group for group in bins):
        raise pytest.UsageError("AQME's three CI bins must all be nonempty; collect the complete suite")
    selected = set(bins[index])
    removed = [item for item in items if item.nodeid not in selected]
    items[:] = [item for item in items if item.nodeid in selected]
    config.hook.pytest_deselected(items=removed)
    config._aqme_ci_collection = (index, len(nodeids), collection_digest(nodeids))


def pytest_collection_finish(session):
    import pytest

    config = session.config
    if not hasattr(config, "_aqme_ci_collection"):
        return
    index, count, digest = config._aqme_ci_collection
    # Read the final items after every collection hook and selection filter.
    nodeids = [item.nodeid for item in session.items]
    if not nodeids:
        raise pytest.UsageError("AQME CI bin has no tests; refusing an empty test run")
    manifest = {
        "bin": index, "total_bins": TOTAL_BINS, "collected_count": count,
        "collection_digest": digest, "nodeids": nodeids,
    }
    plan_path = config.getoption("aqme_ci_plan")
    if plan_path is not None:
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    reporter = config.pluginmanager.getplugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(f"AQME CI bin {index + 1}/{TOTAL_BINS}: {len(nodeids)} of {count} tests")
