"""Compare two runs with the same cases, data snapshot and model settings."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def _token_mean(report):
    usage = [(row["input_tokens"], row["output_tokens"]) for row in report["cases"]]
    if not usage or any(incoming is None or outgoing is None for incoming, outgoing in usage):
        return None
    return mean(incoming + outgoing for incoming, outgoing in usage)


def _improvement(before, after):
    if not before or after is None:
        return None
    return (before - after) / before


def compare_runs(baseline, candidate):
    for name in ("snapshot_hashes", "split", "backend", "model", "model_settings"):
        if baseline.get(name) != candidate.get(name):
            raise ValueError(f"Runs differ in {name}.")
    prior = baseline["cases"]
    next_cases = candidate["cases"]
    if [row["id"] for row in prior] != [row["id"] for row in next_cases]:
        raise ValueError("Case IDs or ordering differ.")
    gained = [new["id"] for old, new in zip(prior, next_cases) if not old["passed"] and new["passed"]]
    regressed = [old["id"] for old, new in zip(prior, next_cases) if old["passed"] and not new["passed"]]
    complex_gain = sum(row["id"] in gained and row["category"] == "analysis" for row in next_cases)
    time_gain = _improvement(baseline.get("p95_ms"), candidate.get("p95_ms"))
    token_gain = _improvement(_token_mean(baseline), _token_mean(candidate))
    measurements = [value for value in (time_gain, token_gain) if value is not None]
    acceptable_overhead = not any(value < -0.20 for value in measurements)
    return {
        "backend": baseline["backend"],
        "gains": gained, "regressions": regressed, "complex_gain": complex_gain,
        "p95_relative_improvement": time_gain, "token_relative_improvement": token_gain,
        "baseline_failure_reasons": dict(Counter(row.get("reason") or "unknown" for row in prior if not row["passed"])),
        "recommended": (
            not regressed and acceptable_overhead
            and (complex_gain >= 2 or any(value >= 0.20 for value in measurements))
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    try:
        comparison = compare_runs(baseline, candidate)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
