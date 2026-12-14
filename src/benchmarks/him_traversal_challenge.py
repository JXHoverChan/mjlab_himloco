"""Random-approach crossing challenge; not a revision of the v3.4 score."""
from dataclasses import dataclass

import numpy as np

from src.benchmarks import him_traversal as base
from src.benchmarks.blind_loco.protocol import digest, stable_seed

PROTOCOL = 'Go2-Blind-Gap-Platform-v1.0'
APPROACH_RANGE_M = (1., 3.)  # root to the near edge at reset; not at command onset
SPAWN_HALF_WIDTH_M = .12
TARGET_CASES = ('gap_40cm_v0.5', 'gap_40cm_v0.8', 'platform_30cm_v0.5', 'platform_30cm_v0.8')
TARGET_SUCCESS_RATE = .90
MIN_UPWARD_NORMAL = .5  # foot -> terrain normal is negative for horizontal support
MAX_CONTACTS_PER_FOOT = 4


def routes():
    return tuple(route for route in base.routes() if route.extension)


def trial_layout(seed):
    """One draw per equal-width approach stratum; order and lateral offsets random."""
    if seed not in base.SEEDS:
        raise ValueError('Unregistered challenge evaluation seed')
    rng = np.random.default_rng(stable_seed(PROTOCOL, seed, 'stratified-xy'))
    count = base.TRIALS_PER_CASE
    low, high = APPROACH_RANGE_M
    distances = low + (high-low) * (rng.permutation(count)+rng.random(count))/count
    lateral = rng.uniform(-SPAWN_HALF_WIDTH_M, SPAWN_HALF_WIDTH_M, size=count)
    return np.column_stack((base.APPROACH_M-distances, lateral)).astype(np.float32)


def protocol_contract():
    return {
        'version': PROTOCOL,
        'cases': [base.case_id(route, speed) for route in routes() for speed in base.SPEEDS],
        'geometry': [base.geometry_contract(route, seed) for seed in base.SEEDS for route in routes()],
        'policies': list(base.POLICIES),
        'evaluation_seeds': list(base.SEEDS),
        'independent_training_seeds_here': False,
        'trials_per_case_per_evaluation_seed': base.TRIALS_PER_CASE,
        'initial_near_edge_distance_range_m': list(APPROACH_RANGE_M),
        'initial_lateral_range_m': [-SPAWN_HALF_WIDTH_M, SPAWN_HALF_WIDTH_M],
        'initial_population': 'one uniform draw per approach stratum; shared across cases and policies',
        'speed_commands_mps': list(base.SPEEDS),
        'actor_input': 'unchanged blind proprioceptive history and ordinary forward command',
        'obstacle_labels_or_timing_to_actor': False,
        'warmup_s': base.SETTLE_SECONDS,
        'control_dt_s': base.STEP_DT,
        'deadline_after_command_s': base.DEADLINE_SECONDS,
        'required_progress_from_command_onset_m': base.ROUTE_LENGTH,
        'corridor_half_width_m': base.HALF_WIDTH,
        'fall_tilt_deg': 70,
        'upper_contact_limit_N': base.CONTACT_N,
        'support_normal_force_minimum_exclusive_N': base.CONTACT_N,
        'support_upward_normal_minimum_exclusive': MIN_UPWARD_NORMAL,
        'support_contact_slots_per_foot': MAX_CONTACTS_PER_FOOT,
        'support_sampling': 'post-control forward; overflow invalidates the assessment',
        'upper_contact_sampling': 'maximum over physics substeps and post-control forward',
        'pit_failure': 'upward loaded terrain contact below -0.015 m or root below -0.25 m on a gap route',
        'support_surface_tolerance_m': base.LANDING_HEIGHT_TOL_M,
        'recovery_margin_from_far_edge_m': base.LANDING_MARGIN_M,
        'recovery_hold_s': base.LANDING_STEPS * base.STEP_DT,
        'recovery': ('First qualify a loaded destination support with the root past the edge. '
                     'Subsequently require a loaded destination support within the same unbroken '
                     'root-beyond-margin interval used to certify recovery. A return before the '
                     'margin clears the interval and witness. No fixed gait or continuous contact.'),
        'failure_names': list(base.FAILURE_NAMES),
        'first_terminal': 'first physical failure, qualified success, or deadline; physical failure wins ties',
        'target_cases': list(TARGET_CASES),
        'target_success_rate_each_case': TARGET_SUCCESS_RATE,
        'qualification': 'engineering challenge only; not a replacement for the frozen tracking or 3.5 terrain scores',
    }


def trial_key(route, seed, case, test, initial_sha, schedule_sha, physics_sha):
    return digest([PROTOCOL, route.name, seed, case, test, initial_sha, schedule_sha, physics_sha])


def destination_support(route, x, y, z):
    """Same geometric predicate for the live contact collector and trace replay."""
    return ((x >= route.gates[0]) & (x <= base.PATCH_SIZE[0] - base.START_LOCAL_X)
            & (abs(y) <= base.HALF_WIDTH)
            & (abs(z - route.destination_height) <= base.LANDING_HEIGHT_TOL_M))


@dataclass(frozen=True)
class Progress:
    """Per-trial state; fields can be NumPy arrays or device tensors."""
    crossed: object
    hold_steps: object
    recovery_witness: object


def advance(route, state, frame, k, origin_x):
    """Single terminal decision shared by the GPU loop and independent CPU replay."""
    x,y,z,up,upper,has,fx,fy,fz,force,pit,env_end = (frame[..., i] for i in range(len(base.TRACE_FIELDS)))
    fallen = (up < base.UPRIGHT_Z_MIN)
    body_contact = upper > base.CONTACT_N
    lane_exit = abs(y) > base.HALF_WIDTH
    pit_fall = (route.kind == 'gap') & ((pit > 0) | (z < -.25))
    unexpected = env_end > 0
    physical_failure = fallen | body_contact | lane_exit | pit_fall | unexpected
    deadline = k == base.SETTLE_STEPS + base.ACTIVE_STEPS - 1

    support = (has > 0) & (force > base.CONTACT_N) & destination_support(route, fx, fy, fz)
    scored = k >= base.SETTLE_STEPS
    crossed = state.crossed | (scored & support & (x >= route.gates[0]))
    holding = crossed & (x >= round(route.gates[0] + base.LANDING_MARGIN_M, 9))
    # `state.crossed`, rather than `crossed`: first touch is never its own witness.
    witness = holding & (state.recovery_witness | (state.crossed & support))
    hold_steps = (state.hold_steps + 1) * holding
    success = scored & (x-origin_x >= base.ROUTE_LENGTH) & (hold_steps >= base.LANDING_STEPS) & witness & ~physical_failure
    return Progress(crossed, hold_steps, witness), success, physical_failure | success | deadline, (
        fallen, body_contact, lane_exit, pit_fall, unexpected, deadline,
    )


def score_batch(route, trace, recorded_steps, scored_origins_x):
    """Re-score only each enrolled world’s valid prefix; require the exact first terminal."""
    trace = np.asarray(trace)
    count = np.asarray(recorded_steps)
    origins = np.asarray(scored_origins_x, dtype=trace.dtype)
    tmax = base.SETTLE_STEPS + base.ACTIVE_STEPS
    if (route not in routes() or trace.ndim != 3 or trace.shape[2] != len(base.TRACE_FIELDS)
            or not np.issubdtype(trace.dtype, np.floating) or not 1 <= len(trace) <= tmax
            or count.shape != (trace.shape[1],) or len(count) == 0 or origins.shape != count.shape
            or not np.issubdtype(count.dtype, np.integer) or (count < 1).any() or (count > len(trace)).any()):
        raise ValueError('Invalid challenge trace shape or logical length')
    prefixes = np.arange(len(trace))[:, None] < count
    data = trace[prefixes]
    if not np.isfinite(data).all() or not np.isfinite(origins).all():
        raise ValueError('Incomplete or nonfinite challenge trace')
    flags = data[:, (5,10,11)]
    if not ((flags == 0) | (flags == 1)).all():
        raise ValueError('Invalid contact or termination flag')
    if ((data[:,5] > 0) & ((data[:,9] <= base.CONTACT_N) | (abs(data[:,7]) > base.HALF_WIDTH))).any():
        raise ValueError('Stored loaded foot violates force or corridor semantics')

    first_contact = np.full(len(count), -1)
    max_forward = np.full(len(count), -np.inf)
    max_side = np.zeros(len(count), dtype=trace.dtype)
    state = Progress(np.zeros(len(count), dtype=bool), np.zeros(len(count), dtype=int), np.zeros(len(count), dtype=bool))
    results = [None] * len(count)
    for k, frame in enumerate(trace):
        active = prefixes[k]
        if not active.any():
            break
        frame = np.where(active[:, None], frame, 0.)
        new, success, terminal, reasons = advance(route, state, frame, k, origins)
        if np.any((terminal & active) != (count == k+1)):
            raise ValueError('Trial must stop at its first success, failure, or deadline')
        first_contact[active & new.crossed & ~state.crossed] = k
        state = new
        max_side = np.maximum(max_side, abs(frame[:,1]))
        if k >= base.SETTLE_STEPS:
            max_forward = np.maximum(max_forward, np.where(active, frame[:,0]-origins, -np.inf))
        for i in np.flatnonzero(count == k+1):
            start = first_contact[i]
            initial = None if start < 0 else {
                't_s': int(start-base.SETTLE_STEPS+1)*base.STEP_DT,
                'foot_xyz_m': trace[start,i,6:9].tolist(), 'force_n': float(trace[start,i,9]),
            }
            results[i] = {'success': bool(success[i]),
                          'failures': [] if success[i] else [n for n,r in zip(base.FAILURE_NAMES,reasons)
                                                            if (r if isinstance(r, bool) else r[i])],
                          'steps': int(count[i]), 'time_s': max(0, k+1-base.SETTLE_STEPS)*base.STEP_DT,
                          'max_forward_m': float(max_forward[i]) if k >= base.SETTLE_STEPS else None,
                          'max_abs_lateral_m': float(max_side[i]), 'crossings': int(new.crossed[i]),
                          'first_crossings': [initial], 'landing_recovery_s': int(new.hold_steps[i])*base.STEP_DT,
                          'recovery_support_observed': bool(new.recovery_witness[i])}
    return results


def score_trace(route, trace, recorded_steps, scored_origin_x):
    trace = np.asarray(trace)
    if trace.ndim != 2 or not isinstance(recorded_steps, (int, np.integer)):
        raise ValueError('Invalid challenge trace or logical length')
    return score_batch(route, trace[:recorded_steps,None,:], [recorded_steps], [scored_origin_x])[0]
