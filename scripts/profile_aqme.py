"""Profile a complete AQME command and export cumulative and exclusive timings."""

import argparse
import cProfile
import json
from pathlib import Path
import pstats
import sys
import time


def profile_call(function, report):
    profiler = cProfile.Profile()
    start = time.perf_counter()
    try:
        return profiler.runcall(function)
    finally:
        elapsed = time.perf_counter() - start
        stats = pstats.Stats(profiler)
        entries = [
            {"file": file, "line": line, "function": name, "calls": total,
             "exclusive_seconds": exclusive, "cumulative_seconds": cumulative}
            for (file, line, name), (_, total, exclusive, cumulative, _) in stats.stats.items()
        ]
        entries.sort(key=lambda item: (-item["cumulative_seconds"], item["file"], item["line"]))
        report = Path(report).resolve()
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({"elapsed_seconds": elapsed, "functions": entries}, indent=2), encoding="utf-8")
        print(f"AQME profile: {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args, command = parser.parse_known_args()
    if command[:1] == ["--"]:
        command = command[1:]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from aqme.aqme import main as aqme_main
    sys.argv = ["aqme", *command]
    return profile_call(aqme_main, args.report)


if __name__ == "__main__":
    main()
