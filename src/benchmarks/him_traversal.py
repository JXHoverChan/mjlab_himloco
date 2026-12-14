"""Frozen 8 m traversals on Go2. Nothing here defines a training reward or observation."""
from dataclasses import asdict, dataclass
import math

from src.benchmarks.blind_loco.protocol import SETTLE_SECONDS, STEP_DT, digest, stable_seed

PROTOCOL = 'Go2-Blind-Traversal-v3.4-8m'
TRIALS_PER_CASE = 256
SEEDS = (20261010, 20261110)  # paired evaluation layouts, not training replicates
POLICIES = ('ordinary_HIM_2_4', 'historical_HIM_3_1', 'LP_HIM_3_1_adaptive')
SPEEDS = (.5, .8)
ROUTE_LENGTH = 8.0
HALF_WIDTH = .75
DEADLINE_SECONDS = 20.0
SETTLE_STEPS = round(SETTLE_SECONDS / STEP_DT)
ACTIVE_STEPS = round(DEADLINE_SECONDS / STEP_DT)
CONTACT_N = 1.0
UPRIGHT_Z_MIN = math.cos(math.radians(70))  # physical failure; not the flat-motion screen
LANDING_STEPS = round(.50 / STEP_DT)
LANDING_MARGIN_M = .35
LANDING_HEIGHT_TOL_M = .015  # contact point may be slightly inside its surface
PATCH_SIZE = (14., 3.2)
START_LOCAL_X = 2.0  # x=-2 .. 12 (world frame relative to the declared route origin)
PIT_DEPTH_M = 1.25
APPROACH_M = 2.
MIN_ROUTE_STRUCTURES = 6
FAILURE_NAMES = ('tilt', 'body_contact', 'lane_exit', 'pit_entry', 'unexpected_env_end', 'deadline')
HARD_TIER_CASES = ('stairs_25cm_up_v0.8', 'rough_30deg_up_v0.8', 'blocks_20cm_v0.8')
TRACE_FIELDS = (
    'root_x_m', 'root_y_m', 'root_z_m', 'upright_z', 'max_upper_contact_N',
    'has_loaded_foot', 'loaded_foot_x_m', 'loaded_foot_y_m', 'loaded_foot_z_m',
    'loaded_foot_force_N', 'pit_foot_contact', 'unexpected_env_end',
)


@dataclass(frozen=True)
class Route:
    name: str
    kind: str
    severity: float
    direction: int = 1
    roughness: float = 0.

    @property
    def extension(self):
        return self.kind in ('gap', 'platform')

    @property
    def destination_height(self):
        return self.severity if self.kind == 'platform' else 0.

    @property
    def gates(self):
        # x offsets describe the **far** boundaries of the obstacles, not the run-up.
        if self.kind == 'stairs':
            return tuple(round(1.25 + .30*i, 9) for i in range(8))
        if self.kind == 'rough':
            return (2., 3., 4., 5., 6., 7.)  # six successive sections of a continuous rough incline
        if self.kind == 'blocks':
            return tuple(round(1.45 + i, 9) for i in range(6))
        if self.kind == 'gap':
            return (round(APPROACH_M + self.severity, 9),)
        if self.kind == 'platform':
            return (APPROACH_M,)
        raise ValueError(self.kind)

    @property
    def minimum_crossings(self):
        return 1 if self.extension else MIN_ROUTE_STRUCTURES


def routes():
    directions = ((1, 'up'), (-1, 'down'))
    return (
        *(Route(f'stairs_{h}cm_{label}', 'stairs', h/100, sign) for h in (15,20,25) for sign,label in directions),
        *(Route(f'rough_{a}deg_{label}', 'rough', a, sign, r) for a,r in ((20,.04),(25,.06),(30,.08)) for sign,label in directions),
        *(Route(f'blocks_{h}cm', 'blocks', h/100) for h in (10,15,20)),
        *(Route(f'gap_{w}cm', 'gap', w/100) for w in (20,40,60)),
        *(Route(f'platform_{h}cm', 'platform', h/100) for h in (20,30,40)),
    )


def case_id(route, speed):
    return f'{route.name}_v{speed:g}'


def box_profile(route):
    """Adjacent closed x intervals with their own top surfaces; no hidden ground plane."""
    start, end = -START_LOCAL_X, PATCH_SIZE[0] - START_LOCAL_X
    if route.kind == 'stairs':
        return tuple((a,b,i*route.direction*route.severity)
                     for i,(a,b) in enumerate(zip((start,*route.gates),(*route.gates,end))))
    if route.kind == 'blocks':
        edges = (start, *(x for b in route.gates for x in (b-.35,b)), end)
        return tuple((a,b,route.severity if i%2 else 0.) for i,(a,b) in enumerate(zip(edges,edges[1:])))
    if route.kind == 'gap':
        return ((start,APPROACH_M,0.),(APPROACH_M,route.gates[0],-PIT_DEPTH_M),(route.gates[0],end,0.))
    if route.kind == 'platform':
        return ((start,APPROACH_M,0.),(APPROACH_M,end,route.severity))
    raise ValueError(route.kind)


def trial_layout(route, seed):
    import numpy as np
    if seed not in SEEDS:
        raise ValueError('Unregistered evaluation seed')
    rng = np.random.default_rng(stable_seed(PROTOCOL, seed, route.name, 'xy'))
    # Both speeds share paired initial positions within each route. All policies use the same layout.
    return rng.uniform((-.15,-.12),(.15,.12),size=(TRIALS_PER_CASE,2)).astype('float32')


def geometry_contract(route, seed):
    return {'route':asdict(route), 'seed':seed, 'patch_size_m':list(PATCH_SIZE),
            'gate_x_m':list(route.gates), 'minimum_crossings':route.minimum_crossings,
            'box_profile_m':[list(p) for p in box_profile(route)] if route.kind!='rough' else None}


def protocol_contract():
    return {
        'version':PROTOCOL, 'policies':list(POLICIES), 'evaluation_seeds':list(SEEDS),
        'trials_per_case_per_evaluation_seed':TRIALS_PER_CASE, 'independent_training_seeds_here':False,
        'speed_commands_mps':list(SPEEDS), 'actor_uses_simulator_or_terrain_data':False,
        'warmup_s':SETTLE_SECONDS, 'deadline_after_command_s':DEADLINE_SECONDS,
        'control_dt_s':STEP_DT, 'required_progress_from_command_onset_m':ROUTE_LENGTH,
        'corridor_half_width_m':HALF_WIDTH, 'upper_contact_limit_N':CONTACT_N, 'fall_tilt_deg':70,
        'crossing':('Body and a loaded foot beyond a fixed far boundary, inside the corridor. '
                    'Jumping over structures is allowed; stepping on every obstacle is not required. '
                    'A rough slope is graded at six ordered sections, not claimed to contain six discrete obstacles.'),
        'landing':('Gap or platform: loaded foot on the far upper surface, body beyond that edge, then '
                   '0.5 s past the recovery margin with no failure before 8 m. No fixed gait or flat-body requirement.'),
        'landing_margin_m':LANDING_MARGIN_M, 'landing_surface_tolerance_m':LANDING_HEIGHT_TOL_M,
        'pit_depth_m':PIT_DEPTH_M, 'challenge_gap_m':.40,'challenge_platform_m':.30,
        'per_case_minimum':.95, 'challenge_minimum':.90,'hard_tier_prespecified_cases':list(HARD_TIER_CASES),
        'min_baseline_delta':.10, 'cases':[case_id(r,v) for r in routes() for v in SPEEDS],
        'geometry':[geometry_contract(r,s) for s in SEEDS for r in routes()],
    }


def trial_key(route, seed, case, test, initial_sha, schedule_sha, physics_sha):
    return digest([PROTOCOL, route.name, seed, case, test, initial_sha, schedule_sha, physics_sha])


def score_trace(route, trace, recorded_steps, scored_origin_x, *, step_dt=STEP_DT):
    """CPU reducer of the control-rate route/contact log, in physical episode order.

    All pre-terminal samples and all failures count. Loaded foot is the furthest
    support contact inside the corridor at that instant. After a trial ends no
    other episode can enter its record. A nonfinite active trace is an error.
    """
    import numpy as np
    trace = np.asarray(trace)
    if trace.ndim != 2 or trace.shape[1] != len(TRACE_FIELDS) or not (1 <= recorded_steps <= SETTLE_STEPS+ACTIVE_STEPS):
        raise ValueError('Invalid logical trace or length')
    data = trace[:recorded_steps]
    if len(data)!=recorded_steps or not np.isfinite(data).all():
        raise ValueError('Incomplete or nonfinite route trace')
    x,y,z,up,upper,has,fx,fy,fz,force,pit,ended = data.T
    for field in (has,pit,ended):
        if any((field!=0)&(field!=1)):
            raise ValueError('Invalid contact or termination flag')
    if (has.astype(bool)&((force<=CONTACT_N)|(np.abs(fy)>HALF_WIDTH))).any():
        raise ValueError('Stored loaded foot does not satisfy contact and corridor semantics')
    boundaries = np.asarray(route.gates,dtype=data.dtype)
    cross_checks = (has.astype(bool)[:,None] & (fx[:,None]>=boundaries) &
                    (x[:,None]>=boundaries))
    if route.extension:
        cross_checks &= (fz[:,None] >= route.destination_height - LANDING_HEIGHT_TOL_M)
    cross_checks[:SETTLE_STEPS,:] = False
    crossed = np.maximum.accumulate(cross_checks,axis=0)
    gates = crossed.sum(axis=1)
    hold = crossed[:,0] & (x>=boundaries[-1]+np.asarray(LANDING_MARGIN_M,dtype=data.dtype))
    index = np.arange(len(x))
    recovery = index - np.maximum.accumulate(np.where(hold,-1,index))
    distance = x-scored_origin_x
    far_enough = distance >= ROUTE_LENGTH
    # Being far past the last obstacle is not evidence of success if there is a collision or reset.
    pit_fall = (route.kind=='gap') & ((pit>.5)|(z<-.25))
    failures = np.stack((up<UPRIGHT_Z_MIN, upper>CONTACT_N, np.abs(y)>HALF_WIDTH, pit_fall,
                         ended>.5, index==SETTLE_STEPS+ACTIVE_STEPS-1),axis=1)
    success = (index>=SETTLE_STEPS) & far_enough & (gates>=route.minimum_crossings)
    if route.extension:
        success &= recovery>=LANDING_STEPS
    success &= ~failures[:,:-1].any(axis=1)  # success on the deadline is on time
    terminal = np.flatnonzero(failures.any(axis=1)|success)
    if len(terminal) != 1 or terminal[0] != len(data)-1:
        raise ValueError('Trial must stop at its first success, failure, or deadline')
    last = int(terminal[0])
    first_crossings = []
    for c in cross_checks.T:
        times = np.flatnonzero(c)
        k = None if not len(times) else times[0]
        first_crossings.append(None if k is None else {'t_s':(int(k)-SETTLE_STEPS+1)*step_dt,
            'foot_xyz_m':[float(fx[k]),float(fy[k]),float(fz[k])], 'force_n':float(force[k])})
    return {'success':bool(success[last]), 'failures':[] if success[last] else
            [f for f,flag in zip(FAILURE_NAMES,failures[last].tolist()) if flag],
            'time_s':max(0,(len(x)-SETTLE_STEPS)*step_dt), 'steps':int(recorded_steps),
            'max_forward_m':float(distance[SETTLE_STEPS:].max()) if len(x)>SETTLE_STEPS else None,
            'max_abs_lateral_m':float(np.abs(y).max()), 'crossings':int(gates[last]),
            'first_crossings':first_crossings, 'landing_recovery_s':float(recovery[last]*step_dt) if route.extension else None}
