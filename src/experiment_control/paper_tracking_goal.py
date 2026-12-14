"""Strict, CPU-only numerical acceptance for a declared tracking objective.

The target is an externally frozen contract, not a new scoring function.  Raw
failed trials and their errors remain in the existing benchmark unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import statistics


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def assess_cells(contract, cells, survival_by_condition):
    """Assess *all* declared cells, without missing-cell or survivor filtering."""
    targets = contract["tracking_targets"]
    expected = {(r["condition"], r["metric"]): r for r in targets}
    actual = {(r["condition"], r["metric"]): r for r in cells}
    if len(expected) != len(targets) or len(actual) != len(cells):
        raise ValueError("Duplicate target or observed cells")
    if set(actual) != set(expected):
        raise ValueError("Observed cells must exactly match the frozen target catalogue")
    conditions = {c for c, _ in expected}
    if set(survival_by_condition) != conditions:
        raise ValueError("Survival must include every declared condition, and no extra conditions")
    checks = []
    for key, target in expected.items():
        row = actual[key]
        error = _number(row["error"], f"error {key}")
        threshold = _number(target["maximum_error"], f"threshold {key}")
        if error < 0 or threshold <= 0 or row["unit"] != target["unit"]:
            raise ValueError(f"Invalid error, threshold or unit: {key}")
        trials = _number(row["trials"], f"trials {key}")
        measured = _number(row["measured_trials"], f"measured_trials {key}")
        if trials <= 0 or not trials.is_integer() or measured != trials:
            raise ValueError(f"Missing or invalid measured trials: {key}")
        checks.append({"condition": key[0], "metric": key[1], "error": error,
                       "maximum": threshold, "passed": error <= threshold})
    total_trials, survivors = 0, 0
    survival_checks = []
    for condition, row in survival_by_condition.items():
        n = _number(row["trials"], "survival trials")
        success = _number(row["survivors"], "survivors")
        if n <= 0 or not n.is_integer() or not success.is_integer() or not 0 <= success <= n:
            raise ValueError("Invalid survival counts")
        count_values = {int(float(r["trials"])) for r in cells if r["condition"] == condition}
        if count_values != {int(n)}:
            raise ValueError("Survival and error populations differ")
        rate = success / n
        survival_checks.append({"condition": condition, "survival": rate,
                                "passed": rate >= contract["survival_minimum"]["each_condition"]})
        total_trials += int(n)
        survivors += int(success)
    macro = {}
    for metric, threshold in contract["macro_maximum"].items():
        values = [x["error"] for x in checks if x["metric"] == metric]
        if not values:
            raise ValueError(f"Missing macro component {metric}")
        value = statistics.fmean(values)
        macro[metric] = {"error": value, "maximum": threshold, "passed": value <= threshold}
    overall = survivors / total_trials
    passed = (all(r["passed"] for r in checks) and all(r["passed"] for r in survival_checks)
              and all(r["passed"] for r in macro.values())
              and overall >= contract["survival_minimum"]["overall"])
    return {"numerical_thresholds_passed": passed, "cell_checks": checks,
            "failed_cells": [r for r in checks if not r["passed"]],
            "macro": macro, "survival_checks": survival_checks,
            "overall_survival": overall, "total_trials": total_trials,
            "formal_goal_complete": False,
            "qualification": "Single-controller numerical assessment only; not three independent training seeds or formal-scale confirmation."}


def assess_benchmark(contract, directory):
    """Verify immutable files and rederive cells/counts from read-only SQLite."""
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "manifest.json").read_text())
    protocol = json.loads((directory / "protocol.json").read_text())
    if manifest["status"] != "complete" or protocol["version"] != contract["evaluation"]["frozen_protocol"]:
        raise ValueError("Incomplete benchmark or wrong frozen protocol")
    files = json.loads((directory / "artifact_manifest.json").read_text())
    if not files or not {"trials.sqlite", "tracking_table.csv", "protocol.json", "manifest.json"} <= set(files):
        raise ValueError("Artifact manifest does not cover required evidence")
    for name, expected in files.items():
        p = (directory / name).resolve()
        if not p.is_relative_to(directory):
            raise ValueError("Artifact path escapes benchmark directory")
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Immutable artifact mismatch: {name}")
    with (directory / "tracking_table.csv").open(newline="") as f:
        cells = list(csv.DictReader(f))
    survival = {}
    expected_trials = protocol["tests_per_condition"] * protocol["trials_per_test"]
    with sqlite3.connect((directory / "trials.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True) as connection:
        if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Database integrity failed")
        for row in cells:
            metric = row["metric"]
            if metric not in ("linear_error", "angular_error"):
                raise ValueError("Unknown metric")
            n, measured, average = connection.execute(
                f"SELECT COUNT(*),COUNT({metric}),AVG({metric}) FROM trials WHERE condition=?",
                (row["condition"],)).fetchone()
            if n != expected_trials or measured != n or n != int(row["trials"]) or measured != int(row["measured_trials"]):
                raise ValueError("Invalid or missing trial population")
            if not math.isclose(average, float(row["error"]), rel_tol=0, abs_tol=1e-12):
                raise ValueError("CSV and raw database error differ")
        for condition, count, survived, measured in connection.execute(
                "SELECT condition,COUNT(*),SUM(survival),COUNT(survival) FROM trials GROUP BY condition"):
            if count != measured or count != expected_trials:
                raise ValueError("Missing or invalid survival observations")
            survival[condition] = {"trials": count, "survivors": survived}
    result = assess_cells(contract, cells, survival)
    result.update(directory=str(directory), verified_artifact_count=len(files),
                  evaluation_seed=protocol["seed"], tests_per_condition=protocol["tests_per_condition"],
                  repeats=protocol["trials_per_test"], checkpoint=manifest["checkpoint"],
                  formal_scale=protocol["tests_per_condition"] == 4096 and protocol["trials_per_test"] == 5)
    return result
