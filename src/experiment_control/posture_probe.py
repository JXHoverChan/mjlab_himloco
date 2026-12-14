"""CPU-only contracts for the nominal original-backend posture diagnosis."""
from __future__ import annotations

from pathlib import Path
import math
import numpy as np

CASES = ("stand", "forward", "backward", "left", "right", "yaw_left", "yaw_right")
COMMANDS = ((0., 0., 0.), (.3, 0., 0.), (-.3, 0., 0.), (0., .2, 0.),
            (0., -.2, 0.), (0., 0., .3), (0., 0., -.3))
LEGS = ("FL", "FR", "RL", "RR")


def admitted_posture_env_counts(reference):
    """Read the declared parallel sizes for a nominal posture assessment."""
    if "admitted_num_envs" in reference:
        counts = reference["admitted_num_envs"]
        if not isinstance(counts, (list, tuple)):
            raise ValueError("admitted_num_envs must list environment counts")
    else:
        counts = (reference["num_envs"],)
    if not counts or any(type(count) is not int or count < 28 for count in counts):
        raise ValueError("Posture admission must cover all 28 nominal groups")
    return tuple(counts)


def nominal_plan(num_envs: int, *, dt: float = .02):
    if type(num_envs) is not int or num_envs < 28 or not math.isclose(dt, .02, abs_tol=1e-12):
        raise ValueError("Require all 28 nominal cases and the original 20 ms control clock")
    groups = np.arange(num_envs) % 28
    case_ids, seeds = groups // 4, groups % 4
    yaw_values = np.array([0., *(np.random.default_rng(s).uniform(-np.pi, np.pi) for s in (1, 2, 3))])
    schedule = np.zeros((num_envs, 1001, 3), dtype=np.float32)
    schedule[:, 100:700] = np.asarray(COMMANDS, dtype=np.float32)[case_ids, None]
    return {"case_ids": case_ids, "seeds": seeds, "yaws": yaw_values[seeds],
            "schedule": schedule, "trace_ids": list(range(28)), "duration_steps": 1000}


def admit_quality_hold(state, stop_receipt, quality, *, driver_alive, child_alive, user_hold):
    """An intentional reviewed stop is distinct from faults and explicit user holds."""
    if user_hold or driver_alive or child_alive:
        raise RuntimeError("A user hold or live previous process prevents GPU admission")
    if (state.get("status") != "failed" or state.get("child_pid") is not None
        or state.get("error") != "RuntimeError('Signal 2; preserve evidence, no blind restart')"
        or stop_receipt.get("actual_error") != state["error"]
        or stop_receipt.get("supervisor_exited") is not True
        or stop_receipt.get("user_hold_claimed") is not False
        or stop_receipt.get("cause") != "intentional evidence-backed controller transition to posture diagnosis"):
        raise RuntimeError("Require the specifically documented intentional quality-review transition")
    if (quality.get("accepted") is not False or quality.get("total_runs") != 28
        or quality.get("gpu_used") is not False
        or quality.get("checkpoint_sha256") != stop_receipt.get("checkpoint_sha256")
        or state.get("completed_updates") != quality.get("completed_updates")
        or Path(state["checkpoint"]).name != f"model_{state['completed_updates']-1}.pt"):
        raise RuntimeError("Quality evidence and completed checkpoint identity differ")
    return state["checkpoint"]


def load_training_admission(path, *, version, reward_profile, milestones):
    """Admit the exact reviewed physical evidence and bounded training plan."""
    import hashlib
    import json
    path=Path(path)
    value=json.loads(path.read_text())
    if (value.get('status') not in ('admitted_for_single_factor_training', 'admitted_for_reviewed_training')
        or value.get('version')!=version or value.get('reward_profile')!=reward_profile
        or value.get('milestones')!=list(milestones)
        or value.get('original_backend_symptom_confirmed') is not True
        or value.get('contact_clock_reviewed') is not True
        or value.get('no_local_gpu') is not True
        or value.get('review_required_after_last_milestone') is not True
        or not value.get('immutable_artifacts_sha256')):
        raise ValueError('Posture training admission or bounded plan differs')
    if value['status'] == 'admitted_for_reviewed_training' and not value.get('interventions'):
        raise ValueError('Reviewed training requires declared interventions')
    for name,digest in value['immutable_artifacts_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Posture admission evidence changed: '+name)
    return value
