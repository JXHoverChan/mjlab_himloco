"""Read-only screening: how far can case-wise selection of archived policies go?"""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from statistics import fmean


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_run(directory, contract, seed):
    # Import only for a real archive audit; neither verifier runs a policy or sim.
    from src.benchmarks.him_tracking.results import verify_run
    from src.experiment_control.paper_tracking_goal import assess_benchmark

    verify_run(directory)
    report = assess_benchmark(contract, directory)
    screening = contract["evaluation"]["screening"]
    if (report["evaluation_seed"], report["tests_per_condition"], report["repeats"]) != (
        seed, screening["tests_per_condition"], screening["repeats"]
    ):
        raise ValueError(f"Different screening scale or layout: {directory}")
    manifest = read(directory / "manifest.json")
    if "epte_contract" not in manifest:
        raise ValueError(f"Missing full-horizon diagnostic contract: {directory}")
    with closing(sqlite3.connect((directory / "trials.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        identities = tuple(db.execute("""
            SELECT condition, repeat, test, level, terrain, initial_sha, command_sha
            FROM trials ORDER BY condition, repeat, test
        """))
        if db.execute("SELECT COUNT(*) FROM trials WHERE failure LIKE '%numerical%'").fetchone()[0]:
            raise ValueError(f"Numerical termination in archive: {directory}")
    return {
        "assessment": report,
        "identities": identities,
        "manifest": manifest,
        "artifact_manifest_sha256": sha(directory / "artifact_manifest.json"),
    }


def require_matching_layout(runs):
    reference = next(iter(runs.values()))
    for label, run in runs.items():
        for key in ("protocol_sha256", "execution_sha256", "compiled_physics", "epte_contract"):
            if run["manifest"][key] != reference["manifest"][key]:
                raise ValueError(f"{label}: different {key}")
        if run["identities"] != reference["identities"]:
            raise ValueError(f"{label}: different trial, reset, command or terrain identity")
    return {r["name"]: r["velocity_type"] for r in reference["manifest"]["protocol"]["conditions"]}


def linear_headroom(cells, modes):
    """Arithmetic what-if, not a prediction that an intervention can fix a mode."""
    linear = [c for c in cells if c["metric"] == "linear_error"]
    return {
        mode: {
            "cells": sum(modes[c["condition"]] == mode for c in linear),
            "macro_excess_contribution_m_s": sum(
                max(0., c["error"] - c["maximum"]) for c in linear if modes[c["condition"]] == mode
            ) / len(linear),
            "macro_if_only_this_mode_met_cell_limits_m_s": fmean(
                min(c["error"], c["maximum"]) if modes[c["condition"]] == mode else c["error"] for c in linear
            ),
        }
        for mode in sorted({modes[c["condition"]] for c in linear})
    }


def summarize_layout(reports, modes, contract):
    """Upper/lower descriptive bounds on this named set, not a deployable selector."""
    targets = {(c["condition"], c["metric"]): c["maximum_error"] for c in contract["tracking_targets"]}
    errors = {label: {(c["condition"], c["metric"]): c["error"] for c in r["cell_checks"]}
              for label, r in reports.items()}
    survival = {label: {c["condition"]: c["survival"] for c in r["survival_checks"]} for label, r in reports.items()}
    if any(set(rows) != set(targets) for rows in errors.values()) or any(set(rows) != set(modes) for rows in survival.values()):
        raise ValueError("Assessment does not cover the frozen condition and metric catalogue")
    bounds = []
    for (condition, metric), target in targets.items():
        values = {label: rows[condition, metric] for label, rows in errors.items()}
        best = min(values.values())
        bounds.append({"condition": condition, "metric": metric, "error": best, "maximum": target,
                       "passed": best <= target, "minimizers": [label for label in values if values[label] == best]})
    support = {}
    for condition in modes:
        values = {label: rows[condition] for label, rows in survival.items()}
        keys = [k for k in targets if k[0] == condition]
        support[condition] = {
            "best_survival": max(values.values()),
            "jointly_feasible_policies": [
                label for label in reports
                if values[label] >= contract["survival_minimum"]["each_condition"]
                and all(errors[label][key] <= targets[key] for key in keys)
            ],
        }
    return {
        "optimistic_metric_minima": bounds,
        "optimistic_macro_error": {m: fmean(c["error"] for c in bounds if c["metric"] == m)
                                   for m in contract["macro_maximum"]},
        # All conditions have the same verified number of trials.
        "optimistic_overall_survival": fmean(c["best_survival"] for c in support.values()),
        "condition_support": support,
        "linear_error_headroom": linear_headroom(bounds, modes),
        "policies": {
            label: {
                "checkpoint_sha256": r["checkpoint"]["sha256"],
                "benchmark_directory": r["directory"],
                "total_trials": r["total_trials"],
                "macro": r["macro"], "overall_survival": r["overall_survival"],
                "passed_cells": sum(c["passed"] for c in r["cell_checks"]),
                "linear_error_headroom": linear_headroom(r["cell_checks"], modes),
            }
            for label, r in reports.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--run", action="append", nargs=3, metavar=("POLICY", "LAYOUT_SEED", "DIRECTORY"), required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Set CUDA_VISIBLE_DEVICES='' for the CPU-only archive review")
    if sha(args.contract) != args.contract_sha256:
        raise ValueError("Frozen goal contract digest mismatch")
    contract = read(args.contract)
    layouts = {str(s): {} for s in contract["evaluation"]["screening"]["evaluation_seeds"]}
    for label, seed, directory in args.run:
        if seed not in layouts or label in layouts[seed]:
            raise ValueError(f"Unexpected layout or duplicate policy: {label}/{seed}")
        layouts[seed][label] = Path(directory).resolve(strict=True)
    candidates = set(next(iter(layouts.values())))
    if len(candidates) < 2 or any(set(d) != candidates for d in layouts.values()):
        raise ValueError("Need the same named policies in all frozen layouts")
    checkpoints = {}
    evidence = {}
    for seed, paths in layouts.items():
        runs = {label: load_run(p, contract, int(seed)) for label, p in paths.items()}
        fingerprints = {label: r["manifest"]["checkpoint"]["sha256"] for label, r in runs.items()}
        if len(set(fingerprints.values())) != len(fingerprints) or (checkpoints and checkpoints != fingerprints):
            raise ValueError("Policies must be distinct and keep their identity across layouts")
        checkpoints = fingerprints
        modes = require_matching_layout(runs)
        result = summarize_layout({label: r["assessment"] for label, r in runs.items()}, modes, contract)
        first = next(iter(runs.values()))
        result.update(
            matched_trials=len(first["identities"]), protocol_sha256=first["manifest"]["protocol_sha256"],
            execution_sha256=first["manifest"]["execution_sha256"],
            artifact_manifest_sha256={label: r["artifact_manifest_sha256"] for label, r in runs.items()},
        )
        evidence[seed] = result
    conditions = next(iter(evidence.values()))["condition_support"]
    shared_support = {
        condition: sorted(set.intersection(*(
            set(r["condition_support"][condition]["jointly_feasible_policies"]) for r in evidence.values()
        ))) for condition in conditions
    }
    print(json.dumps({
        "scope": "CPU-only frozen-layout screening of named archived policies; separate optimistic metric/survival choices are not a controller or a theoretical limit.",
        "goal_contract_sha256": args.contract_sha256, "formal_goal_complete": False,
        "layouts": evidence, "same_policy_meets_local_gates_in_all_layouts": shared_support,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
