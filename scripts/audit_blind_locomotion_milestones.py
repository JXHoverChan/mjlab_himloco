"""CPU-only paired diagnosis of completed screening stages in a server campaign.

Never starts a simulation or replaces the frozen acceptance score. Execute in
the campaign's immutable source root to use its evaluator and checkpoint paths.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from statistics import fmean


IDENTITY = ("condition", "repeat", "test", "terrain", "level", "initial_sha",
            "command_sha", "cmd_vx", "cmd_vy", "cmd_yaw")
MOTIONS = ("linear_error", "angular_error")


def score_floor(rows, metric):
    """Best possible mean if only currently failed trials change, not a new score."""
    n = len(rows)
    if n == 0:
        raise ValueError("No trials in score cell")
    if any(r["survival"] not in (0, 1) or not math.isfinite(r[metric]) or r[metric] < 0 for r in rows):
        raise ValueError("Expected finite nonnegative errors and binary survival")
    completed = [r[metric] for r in rows if r["survival"]]
    return {"trials": n, "failures": n - len(completed),
            "error": fmean(r[metric] for r in rows),
            "failure_only_lower_bound": math.fsum(completed) / n,
            "completed_mean_for_diagnosis": fmean(completed) if completed else None}


def region(row, case):
    if case["velocity_type"] == "combined" and case["range_scale"] == 2:
        if abs(row["cmd_vx"]) > 1 and abs(row["cmd_yaw"]) > 1:
            return "combined_r2_high_vx_and_yaw"
        return "combined_r2_other"
    if case["velocity_type"] == "linear":
        return ("linear_both_axes" if abs(row["cmd_vx"]) >= .2 and abs(row["cmd_vy"]) >= .2
                else "linear_other")
    return case["velocity_type"]


def paired_case(old, new, case, metrics):
    """Partition matched error deltas without changing or dropping any trial."""
    if len(old) != len(new) or not old:
        raise ValueError("Paired trial populations differ")
    groups = defaultdict(list)
    exit_pairs, high_exit_pairs = [], []
    for a, b in zip(old, new, strict=True):
        if any(a[k] != b[k] for k in IDENTITY):
            raise ValueError("Paired initial state, terrain, or command identity differs")
        command_region = region(a, case)
        groups[command_region, f"{a['survival']}->{b['survival']}"].append((a, b))
        if any("patch_exit" in r["failure"].split(",") for r in (a, b)):
            record = {k: a[k] for k in ("repeat", "test", "terrain", "level", "cmd_vx", "cmd_vy", "cmd_yaw")} | {
                "before": {k: a[k] for k in ("failure", "end_time_s", "samples")},
                "after": {k: b[k] for k in ("failure", "end_time_s", "samples")}}
            exit_pairs.append(record)
            if command_region == "combined_r2_high_vx_and_yaw":
                high_exit_pairs.append(record)
    parts = []
    for (command_region, transition), pairs in sorted(groups.items()):
        reasons = Counter((a["failure"], b["failure"]) for a, b in pairs)
        deltas = {m: math.fsum(b[m] - a[m] for a, b in pairs) for m in metrics}
        parts.append({"region": command_region, "survival_transition": transition, "trials": len(pairs),
                      "error_delta_sum": deltas, "mean_delta": {m: d / len(pairs) for m, d in deltas.items()},
                      "failure_transitions": [{"before": a, "after": b, "trials": n}
                                              for (a, b), n in sorted(reasons.items())]})
    return {"parts": parts, "patch_exit_pairs": exit_pairs, "high_command_patch_exit_pairs": high_exit_pairs}


def read_json(path):
    return json.loads(path.read_text())


def load_stage(contract, stage, field, campaign):
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance
    from src.benchmarks.him_tracking.results import verify_run
    from src.experiment_control.paper_tracking_goal import assess_benchmark

    n = stage["completed_updates"]
    recorded = stage[field]
    directory = Path(recorded["directory"]).resolve(strict=True)
    if directory.parent != campaign or directory.name != f"eval_{n}_seed{recorded['evaluation_seed']}":
        raise ValueError("Assessment directory is not this campaign's registered stage")
    verified = verify_run(directory)
    actual = assess_benchmark(contract, directory)
    manifest = read_json(directory / "manifest.json")
    checkpoint = actual["checkpoint"]
    screening = contract["evaluation"]["screening"]
    if (actual != recorded or actual["tests_per_condition"] != screening["tests_per_condition"]
            or actual["repeats"] != screening["repeats"] or actual["evaluation_seed"] not in screening["evaluation_seeds"]
            or len(actual["cell_checks"]) != contract["evaluation"]["reported_cells"]
            or verified["conditions"] != contract["evaluation"]["conditions"]
            or checkpoint["iteration"] != n - 1 or checkpoint["path"] != stage["checkpoint"]):
        raise ValueError("Stage assessment, checkpoint identity, or frozen screening protocol differs")
    cp = Path(checkpoint["path"])
    saved = read_json(cp.parent / "checkpoint_complete.json")
    if (saved["completed_updates"] != n or saved["sha256"] != checkpoint["sha256"]
            or saved["nan_guard_enabled"] is not True or saved["guard_class"] != "TrainingNanGuard"):
        raise ValueError("Durable stage checkpoint lacks required numerical diagnostics")
    runtime = validate_runtime_provenance(read_json(directory / "runtime.json"))
    rows = defaultdict(list)
    with closing(sqlite3.connect((directory / "trials.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute("SELECT * FROM trials ORDER BY condition,repeat,test"):
            rows[row["condition"]].append(row)
    cells = []
    for check in actual["cell_checks"]:
        cell = score_floor(rows[check["condition"]], check["metric"])
        if not math.isclose(cell["error"], check["error"], abs_tol=1e-12, rel_tol=0):
            raise ValueError("Read-only recomputation differs from frozen assessment")
        cells.append(check | cell)
    macro = {m: actual["macro"][m] | {
        "failure_only_lower_bound": fmean(c["failure_only_lower_bound"] for c in cells if c["metric"] == m),
        "cells_over_target_even_at_bound": sum(c["failure_only_lower_bound"] > c["maximum"]
                                                for c in cells if c["metric"] == m)} for m in MOTIONS}
    failures = Counter((r["condition"], r["terrain"], r["failure"]) for rs in rows.values() for r in rs if not r["survival"])
    artifacts = read_json(directory / "artifact_manifest.json")
    report = {"updates": n, "evaluation_seed": actual["evaluation_seed"], "checkpoint_sha256": checkpoint["sha256"],
              "directory": str(directory), "manifest_sha256": artifacts["manifest.json"],
              "trials_sha256": artifacts["trials.sqlite"], "runtime_fingerprints": runtime,
              "trial_count": verified["trials"], "macro": macro, "cells": cells,
              "overall_survival": actual["overall_survival"], "survival_checks": actual["survival_checks"],
              "failures": [{"condition": c, "terrain": t, "flags": f, "trials": count}
                           for (c, t, f), count in sorted(failures.items())]}
    return report, manifest, rows


def compare_stages(left, right, *, equal_updates=False):
    a, am, ar = left
    b, bm, br = right
    for key in ("protocol_sha256", "execution_sha256", "compiled_physics"):
        if am[key] != bm[key]:
            raise ValueError(f"Cannot pair different {key}")
    if a["checkpoint_sha256"] == b["checkpoint_sha256"]:
        raise ValueError("Pair must use distinct weights")
    if a["evaluation_seed"] != b["evaluation_seed"]:
        raise ValueError("Cannot pair different evaluation seeds")
    if equal_updates and a["updates"] != b["updates"]:
        raise ValueError("Campaign contrast requires equal successful updates")
    if not equal_updates and a["updates"] >= b["updates"]:
        raise ValueError("Within-campaign pair must be in chronological order")
    cases = {c["name"]: c for c in am["protocol"]["conditions"]}
    metric_cells = Counter(c["metric"] for c in b["cells"])
    diagnostics = {}
    contributions = defaultdict(lambda: defaultdict(float))
    for name, case in cases.items():
        metrics = tuple(c["metric"] for c in b["cells"] if c["condition"] == name)
        result = paired_case(ar[name], br[name], case, metrics)
        for p in result["parts"]:
            p["macro_delta_contribution"] = {m: d / (len(br[name]) * metric_cells[m])
                                              for m, d in p["error_delta_sum"].items()}
            for m, d in p["macro_delta_contribution"].items():
                contributions[m][p["region"], p["survival_transition"]] += d
        diagnostics[name] = result
    deltas = {m: b["macro"][m]["error"] - a["macro"][m]["error"] for m in MOTIONS}
    for m, d in deltas.items():
        if not math.isclose(math.fsum(contributions[m].values()), d, abs_tol=1e-12, rel_tol=0):
            raise ValueError("Paired decomposition does not recover the all-trial macro difference")
    return {"before": a["updates"], "after": b["updates"], "evaluation_seed": b["evaluation_seed"],
            "paired_trials": b["trial_count"], "macro_delta": deltas, "by_condition": diagnostics,
            "macro_contributions": {m: [{"region": r, "survival_transition": t, "delta": d}
                                        for (r, t), d in sorted(v.items())] for m, v in contributions.items()}}


def rederive_finalized_plateau(contract, state, campaign):
    """Recover a decision, not a failed simulation or an unfinished assessment.

    2.2 compared structured metric records instead of their scalar errors.
    Admit only that known post-assessment exception, with all original stages
    and their numerical/physical evidence independently verified. Never
    write a new status into the original campaign's state file.
    """
    from scripts.run_lp_acrl_cycle import sha
    from src.experiment_control.blind_campaign import plateau_review

    recent = [s for s in state['stages'] if s['completed_updates'] >= 10001][-3:]
    keys = ('assessment', 'second_evaluation_seed')
    if (state['status'] != 'failed' or state['version'] != '2.2' or state.get('child_pid') is not None
            or not state.get('finished') or len(recent) != 3
            or state.get('error') != repr(TypeError("'<' not supported between instances of 'dict' and 'dict'"))):
        raise ValueError('Not the archived 2.2 post-assessment plateau schema error')
    latest = recent[-1]
    expected_seeds = contract['evaluation']['screening']['evaluation_seeds']
    if (state['completed_updates'] != latest['completed_updates'] or state['checkpoint'] != latest['checkpoint']
            or state['stage'] != f"eval_{latest['completed_updates']}_seed{expected_seeds[-1]}_verify"
            or all(latest[k]['numerical_thresholds_passed'] for k in keys)):
        raise ValueError('The final published checkpoint or post-assessment stage is not a plateau decision')
    required_exits = set()
    for stage in recent:
        n = stage['completed_updates']
        if [stage[k]['evaluation_seed'] for k in keys] != expected_seeds:
            raise ValueError('Mature screening seeds differ from the frozen contract')
        required_exits.update((f'train_{n}', f'checkpoint_{n}'))
        for seed in expected_seeds:
            tag = f'eval_{n}_seed{seed}'
            required_exits.update((tag, tag+'_verify'))
    codes = state['exit_codes']
    if not required_exits <= codes.keys() or any(type(v) is not int or v != 0 for v in codes.values()):
        raise ValueError('A non-decision stage did not complete successfully; do not infer a plateau hold')

    source_record = campaign/'source_hashes.json'
    source_root = Path(state['source_root']).resolve(strict=True)
    source_hashes = read_json(source_record)
    frozen = {str(source_record): sha(source_record)}
    for relative in ('src/experiment_control/blind_campaign.py', 'scripts/run_blind_locomotion_campaign.py'):
        file = source_root/relative
        if sha(file) != source_hashes[relative]:
            raise ValueError('The failed supervisor source no longer matches its launch fingerprint')
        frozen[str(file)] = source_hashes[relative]

    summaries, references = [], []
    for key in keys:
        runs = [load_stage(contract, stage, key, campaign) for stage in recent]
        # Ensure the saved metrics describe the same worlds and commands at each update.
        for before, after in zip(runs, runs[1:]):
            compare_stages(before, after)
        for report, manifest, _ in runs:
            directory = Path(report['directory'])
            references.append((directory, manifest, None))
            summaries.append({k: report[k] for k in ('updates', 'evaluation_seed', 'directory', 'trial_count',
                                                      'manifest_sha256', 'trials_sha256', 'macro')})
    decision = plateau_review(recent)
    if decision is None:
        raise ValueError('Recomputed plateau rule does not authorize diagnosis')
    return {'original_status': state['status'], 'original_error': state['error'], 'decision': decision,
            'screening': summaries, 'restarted': False}, references, frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-state", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--updates", type=int, nargs="+", required=True)
    parser.add_argument("--reference-campaign-state", type=Path,
                        help="Compare each completed stage to the same update and evaluation seed in a distinct campaign")
    args = parser.parse_args()
    if args.updates != sorted(set(args.updates)) or (len(args.updates) < 2 and args.reference_campaign_state is None):
        parser.error("Provide ascending completed stages, at least two without a reference campaign")
    contract = read_json(args.contract)
    state = read_json(args.campaign_state)
    if Path(state["source_root"]).resolve(strict=True) != Path.cwd():
        raise ValueError("Run from the evaluated campaign's source root")
    stages = {s["completed_updates"]: s for s in state["stages"]}
    reference_stages = None
    if args.reference_campaign_state is not None:
        if args.reference_campaign_state.resolve() == args.campaign_state.resolve():
            raise ValueError("Use two distinct campaigns for the equal-update contrast")
        reference = read_json(args.reference_campaign_state)
        if reference["seed"] != state["seed"]:
            raise ValueError("Equal-update contrast requires the same training seed, not independent confirmation")
        reference_stages = {s["completed_updates"]: s for s in reference["stages"]}
        exposure = {}
        for name, st, p in (("reference", reference, args.reference_campaign_state), ("candidate", state, args.campaign_state)):
            plan = read_json(p.resolve().parent / "plan.json")
            exposure[name] = {"version": st["version"], "num_envs": st["selected_num_envs"],
                              "rollout_steps": plan["rollout_steps"], "optimizer_epochs": plan["optimizer_epochs"],
                              "optimizer_minibatches": plan["optimizer_minibatches"]}
            if any(type(exposure[name][key]) is not int or exposure[name][key] <= 0 for key in
                   ("num_envs", "rollout_steps", "optimizer_epochs", "optimizer_minibatches")):
                raise ValueError("Invalid training exposure metadata")
    runs = defaultdict(list)
    reports = []
    campaign_pairs = []
    for n in args.updates:
        stage = stages[n]
        for field in ("assessment", "second_evaluation_seed"):
            if field == "second_evaluation_seed" and n < 10001 and field not in stage:
                continue
            run = load_stage(contract, stage, field, args.campaign_state.resolve().parent)
            report = run[0]
            reports.append(report)
            runs[report["evaluation_seed"]].append(run)
            if reference_stages is not None:
                previous = load_stage(contract, reference_stages[n], field, args.reference_campaign_state.resolve().parent)
                comparison = compare_stages(previous, run, equal_updates=True)
                comparison["candidate_checkpoint"] = report["checkpoint_sha256"]
                comparison["reference_checkpoint"] = previous[0]["checkpoint_sha256"]
                comparison["training_exposure"] = {k: v | {"environment_steps": n * v["num_envs"] * v["rollout_steps"]}
                                                   for k, v in exposure.items()}
                comparison["equal_update_scale"] = all(exposure["reference"][k] == exposure["candidate"][k] for k in
                                                       ("num_envs", "rollout_steps", "optimizer_epochs", "optimizer_minibatches"))
                campaign_pairs.append(comparison)
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU audit initialized CUDA")
    print(json.dumps({"scope": "Read-only, full frozen screening populations; no new scores or simulation.",
                      "bound": "All currently failed trials set to zero error, unchanged completed trials and denominator; not an achievable estimate.",
                      "observed_at_utc": datetime.now(timezone.utc).isoformat(),
                      "training_seed": state["seed"], "stages": reports,
                      "comparisons": [compare_stages(a, b) for rr in runs.values() for a, b in zip(rr, rr[1:])],
                      "equal_update_campaign_comparisons": campaign_pairs},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
