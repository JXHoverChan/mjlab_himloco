"""Recompute the line-speed deficit from complete archived trials (CPU only).

Counterfactual floors change only the specified nonnegative error terms. They
are arithmetic bounds, not new scores, simulated policies, or causal estimates.
"""

import argparse
from collections import defaultdict
from contextlib import closing
import json
import math
import os
from pathlib import Path
import sqlite3

from scripts.audit_blind_locomotion_milestones import score_floor
from scripts.audit_him_tracking_envelope import load_run, read, require_matching_layout, sha


FOCUS = "coverage_gap_slice"


def in_focus(case, row):
    """Use the original command-distribution audit's predeclared slices."""
    mode = case["velocity_type"]
    if mode == "linear":
        if row["cmd_yaw"] != 0:
            raise ValueError("Pure planar trial has nonzero yaw")
        return abs(row["cmd_vx"]) > .2 and abs(row["cmd_vy"]) > .2
    if mode == "combined":
        return case["range_scale"] == 2 and abs(row["cmd_vx"]) > 1 and abs(row["cmd_yaw"]) > 1
    raise ValueError("Line-speed cells require linear or combined commands")


def describe_cell(case, rows, target):
    metric = "linear_error"
    base = score_floor(rows, metric)
    n = base["trials"]
    focus = [r for r in rows if in_focus(case, r)]
    other = [r for r in rows if not in_focus(case, r)]
    other_survived = [r for r in other if r["survival"]]
    stay_sum = math.fsum(r[metric] for r in other_survived)
    # Every diagnostic retains the full denominator. Unchanged entries here
    # survive the complete rollout; no missing tracking error is imputed.
    required = max(0., stay_sum - n * target)
    return {
        **base, "maximum_error": target,
        "coverage_gap_slice_trials": len(focus),
        "coverage_gap_slice_failures": sum(not r["survival"] for r in focus),
        "coverage_gap_slice_lower_bound": math.fsum(r[metric] for r in other) / n,
        "failure_or_coverage_gap_slice_lower_bound": stay_sum / n,
        "other_surviving_trials": len(other_survived),
        "minimum_other_survivor_mean_error_reduction_to_pass": (
            required / len(other_survived) if other_survived else 0.
        ),
    }


def split_pair(case, old, new):
    """Exact additive attribution to paired groups, not a causal contrast."""
    if len(old) != len(new) or not old:
        raise ValueError("Incomplete paired population")
    groups = defaultdict(list)
    for a, b in zip(old, new, strict=True):
        if any(a[k] != b[k] for k in (
            "repeat", "test", "terrain", "level", "initial_sha", "command_sha", "cmd_vx", "cmd_vy", "cmd_yaw"
        )):
            raise ValueError("Different command, terrain, or initial state")
        groups[in_focus(case, a), a["survival"], b["survival"]].append(b["linear_error"] - a["linear_error"])
    return [
        {FOCUS: focus, "reference_survived": bool(a), "candidate_survived": bool(b), "trials": len(deltas),
         "mean_delta_within_group": math.fsum(deltas) / len(deltas),
         "contribution_to_full_cell_mean_delta": math.fsum(deltas) / len(old)}
        for (focus, a, b), deltas in sorted(groups.items())
    ]


def get_rows(directory, cells, expected_n):
    grouped = defaultdict(list)
    with closing(sqlite3.connect((directory / "trials.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute("SELECT * FROM trials ORDER BY condition, repeat, test"):
            if row["condition"] in cells:
                grouped[row["condition"]].append(dict(row))
    if set(grouped) != set(cells) or any(len(rs) != expected_n for rs in grouped.values()):
        raise ValueError("Incomplete frozen line-speed cells")
    return grouped


def audit(contract, layouts, reference, runtime_config):
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance, validate_selected_runtime

    validated_backend = validate_selected_runtime(runtime_config)["expected_sha256"]
    targets = {r["condition"]: r["maximum_error"] for r in contract["tracking_targets"] if r["metric"] == "linear_error"}
    screening = contract["evaluation"]["screening"]
    n = screening["tests_per_condition"] * screening["repeats"]
    results, previous_weights = {}, None
    for seed, archives in layouts.items():
        runs, runtime_digests = {}, {}
        directories = {label: data[0] for label, data in archives.items()}
        for label, (directory, artifact_sha, runtime_sha) in archives.items():
            # The historical CLI writes runtime.json outside the benchmark's
            # manifest. It has an independent input digest and backend gate.
            if (sha(directory / "artifact_manifest.json"), sha(directory / "runtime.json")) != (artifact_sha, runtime_sha):
                raise ValueError(f"Archive or runtime input digest differs: {directory}")
            runs[label] = load_run(directory, contract, seed)
            validate_runtime_provenance(read(directory / "runtime.json"))
            runtime_digests[label] = runtime_sha
        require_matching_layout(runs)
        weights = {label: run["manifest"]["checkpoint"]["sha256"] for label, run in runs.items()}
        if len(set(weights.values())) != len(weights) or (previous_weights is not None and weights != previous_weights):
            raise ValueError("Distinct policies must keep their identity across layouts")
        previous_weights = weights
        manifest = runs[reference]["manifest"]
        cases = {c["name"]: c for c in manifest["protocol"]["conditions"]
                 if c["velocity_type"] in ("linear", "combined")}
        if set(cases) != set(targets):
            raise ValueError("Incomplete frozen line-speed catalogue")
        rows = {label: get_rows(directory, cases, n) for label, directory in directories.items()}
        cells = {}
        for name, case in cases.items():
            values = {lab: describe_cell(case, db[name], targets[name]) for lab, db in rows.items()}
            pairs = {lab: split_pair(case, rows[reference][name], db[name]) for lab, db in rows.items() if lab != reference}
            for lab, run in runs.items():
                main = next(c["error"] for c in run["assessment"]["cell_checks"]
                            if c["metric"] == "linear_error" and c["condition"] == name)
                if not math.isclose(main, values[lab]["error"], rel_tol=0., abs_tol=1e-12):
                    raise ValueError("Archive score disagrees with descriptive split")
            for label, groups in pairs.items():
                if not math.isclose(math.fsum(g["contribution_to_full_cell_mean_delta"] for g in groups),
                                    values[label]["error"] - values[reference]["error"], rel_tol=0., abs_tol=1e-12):
                    raise ValueError("Paired decomposition did not recover the full-cell delta")
            cells[name] = {"policies": values, "paired_groups_vs_reference": pairs}
        results[seed] = {"checkpoints": weights, "matched_trials_per_policy": manifest["trials"],
                         "protocol_sha256": manifest["protocol_sha256"], "execution_sha256": manifest["execution_sha256"],
                         "archive_manifests": {k: run["artifact_manifest_sha256"] for k, run in runs.items()},
                         "runtime_receipts": runtime_digests,
                         "benchmark_directories": {k: str(p) for k, p in directories.items()}, "cells": cells}
    return {"reference_policy": reference, "verified_backend": validated_backend,
            "scope": ("Frozen raw score and full trial denominators; floors are hypothetical partial fixes with unchanged "
                      "errors outside the designated subsets, not attainability bounds on a changed policy. "
                      "Per-layout pairing does not represent multiple training seeds."),
            "coverage_gap_slice": ("linear: abs(vx)>0.2 and abs(vy)>0.2, zero yaw; "
                                   "combined r2: abs(vx)>1 and abs(yaw)>1; combined r1: no high-high slice"),
            "formal_goal_complete": False, "layouts": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--run", action="append", nargs=5,
                        metavar=("POLICY", "SEED", "DIRECTORY", "ARTIFACT_SHA256", "RUNTIME_SHA256"), required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Set CUDA_VISIBLE_DEVICES='' before CPU-only archive review")
    if sha(args.contract) != args.contract_sha256:
        raise ValueError("Frozen goal contract digest mismatch")
    contract = read(args.contract)
    layouts = {seed: {} for seed in contract["evaluation"]["screening"]["evaluation_seeds"]}
    for label, seed, directory, artifact_sha, runtime_sha in args.run:
        s = int(seed)
        if s not in layouts or label in layouts[s]:
            raise ValueError(f"Unexpected layout or duplicate policy: {label}/{seed}")
        layouts[s][label] = (Path(directory).resolve(strict=True), artifact_sha, runtime_sha)
    labels = set(next(iter(layouts.values())))
    if args.reference not in labels or len(labels) < 2 or any(set(rows) != labels for rows in layouts.values()):
        raise ValueError("Same distinct policies required in both layouts")
    result = audit(contract, layouts, args.reference, args.runtime_config)
    print(json.dumps({"goal_contract_sha256": args.contract_sha256, **result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
