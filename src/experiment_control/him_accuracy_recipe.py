"""The real, versioned full-terrain CLI for the 6.31 A800-equivalent virtual-batch v36 H=24 candidate on node224 (4x4096=16384, grad_accum=4, epochs=5, max_violation=3.0).

Capacity measurements and formal training share this command builder.  This
avoids the legacy 2.x benchmark's different terrain, reward and command recipe.
"""
from __future__ import annotations

import math
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import partial
from pathlib import Path
import statistics
import sys

VERSION = '7.1'
REWARD_PROFILE = 'paper_stable_rest_laplace_v38'
CAPACITY_CASES = ((4096, 8),)
ROLLOUT_STEPS, ROLLOUT_CHUNKS, GRADIENT_ACCUMULATION_STEPS = 24, 4, 4
EPOCHS, MINIBATCH_SAMPLES = 5, 49152
CAPACITY_UPDATES, WARMUP_UPDATES = 29, 5
FIRST_REVIEW, TRAJECTORY_LIMIT = 1501, 30001
ACTOR_HISTORY_LENGTH = 24
ENABLE_AUX_TERRAIN_STATE = True
FOOT_FRICTION_RANGE = (0.54, 0.72)
EPISODE_LENGTH_S = 20.0
PUSH_INTERVAL_S = (8.0, 12.0)
PUSH_PLANAR_ONLY = True
TASK_PRIOR_PROFILE = 'benchmark_aligned_v7'
LP_WINDOW_SIZE = 6
LP_TEMPERATURE = 0.20
LP_REFERENCE_MIX_RATIO = 0.12
LEARNING_RATE = 2.5e-4
ENCODER_LEARNING_RATE = 0.0005
MIN_LEARNING_RATE = 1.0e-4
MAX_LEARNING_RATE = 4.0e-4
DESIRED_KL = 0.0140
ENTROPY_COEF = 0.0016
HIM_TEMPERATURE = 0.25
SWAP_LOSS_COEF = 1.0
ESTIMATION_LOSS_COEF = 2.5
AUX_OBS_GROUP = 'aux_state'
AUX_STATE_DIM = 16
AUX_HIDDEN_DIMS = (256, 128)
AUX_LOSS_COEF = 2.0
RESUME_KL_GRACE_ITERS = 16
ACTOR_MIRROR_LOSS_COEF = 0.0
ACTOR_MIRROR_CHUNK_SIZE = 4096
ACTOR_MIRROR_PHASE_NEGATE = False
ACTOR_MIRROR_WARMUP_ITERS = 0
KL_ADAPT_SCOPE = 'iteration'
SOURCE_ENCODER_HIDDEN_DIMS = (512, 256, 128)
SOURCE_ENCODER_DECOUPLE_VELOCITY = True
VELOCITY_CONV_CHANNELS = 128
VELOCITY_CONV_DILATIONS = (1, 2, 4)
VELOCITY_HIDDEN_DIMS = (256, 128)
ACTOR_TEMPORAL_CHANNELS = 128
ACTOR_TEMPORAL_DIM = 64
ACTOR_TEMPORAL_MODE = 'pool6'
ACTOR_TEMPORAL_LAYERNORM = True
COMMAND_REFERENCE = (
    0.020, 0.022, 0.026, 0.046, 0.026, 0.056, 0.024, 0.042,
    0.018, 0.026, 0.034, 0.090, 0.132, 0.148,
    0.022, 0.026, 0.034, 0.042, 0.050, 0.058, 0.058,
)


def configuration_snapshot(value):
    """Structural CPU admission snapshot, including scene enums/partial factories.

    The LP episode contract deliberately supports a smaller set of types; it
    must not be expanded just to compare two entire application configurations.
    """
    if isinstance(value, Enum):
        return {'enum':f'{type(value).__module__}.{type(value).__qualname__}', 'name':value.name}
    if is_dataclass(value):
        return {'type':f'{type(value).__module__}.{type(value).__qualname__}',
                **{f.name:configuration_snapshot(getattr(value,f.name)) for f in fields(value)}}
    if isinstance(value, partial):
        return {'partial':configuration_snapshot(value.func),'args':configuration_snapshot(value.args),
                'keywords':configuration_snapshot(value.keywords)}
    if isinstance(value,dict):
        return {str(k):configuration_snapshot(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [configuration_snapshot(v) for v in value]
    if isinstance(value,Path):
        return {'path':str(value)}
    if isinstance(value,slice):
        return {'slice':configuration_snapshot((value.start,value.stop,value.step))}
    if callable(value):
        return f'{value.__module__}.{value.__qualname__}'
    if value is None or isinstance(value,(str,int,float,bool)):
        return value
    raise TypeError(f'Unsupported whole-configuration value: {type(value)}')


def flags_from_command(command):
    if command[1:5] != ['-u', '-m', 'scripts.train', 'Unitree-Go2-HIM-LP-ACRL']:
        raise ValueError('Not the real HIM training entry')
    pairs = command[5:]
    if len(pairs) % 2:
        raise ValueError('Malformed training arguments')
    flags = dict(zip(pairs[::2], pairs[1::2], strict=True))
    if len(flags) * 2 != len(pairs) or any(not k.startswith('--') for k in flags):
        raise ValueError('Duplicate or malformed training flags')
    return flags


def training_command(template, root, output, *, num_envs, mini_batches, target, tag, checkpoint=None):
    if (num_envs, mini_batches) not in CAPACITY_CASES:
        raise ValueError('Unreviewed full-update capacity case')
    if not 0 < target <= TRAJECTORY_LIMIT:
        raise ValueError('Cumulative successful-update limit exceeded')
    root, output = Path(root), Path(output)
    flags = flags_from_command(template)
    flags.pop('--checkpoint-file', None)
    name = f'him_blind_{VERSION.replace(".", "_")}_decoupled_{tag}_env{num_envs}_seed42'
    flags.update({
        '--reward-profile': REWARD_PROFILE,
        '--env.scene.num-envs': str(num_envs),
        '--env.actor-history-length': str(ACTOR_HISTORY_LENGTH),
        '--env.enable-aux-terrain-state': str(ENABLE_AUX_TERRAIN_STATE),
        '--env.foot-friction-range': f'({FOOT_FRICTION_RANGE[0]},{FOOT_FRICTION_RANGE[1]})',
        '--env.episode-length-s': str(EPISODE_LENGTH_S),
        '--env.push-interval-s': f'({PUSH_INTERVAL_S[0]},{PUSH_INTERVAL_S[1]})',
        '--env.push-planar-only': str(PUSH_PLANAR_ONLY),
        '--env.lp-acrl.task-prior-profile': TASK_PRIOR_PROFILE,
        '--env.lp-acrl.window-size': str(LP_WINDOW_SIZE),
        '--env.lp-acrl.temperature': str(LP_TEMPERATURE),
        '--env.lp-acrl.reference-mix-ratio': str(LP_REFERENCE_MIX_RATIO),
        '--env.lp-acrl.command-reference': '(' + ','.join(repr(x) for x in COMMAND_REFERENCE) + ')',
        '--agent.algorithm.num-mini-batches': str(mini_batches),
        '--agent.algorithm.num-learning-epochs': str(EPOCHS),
        '--agent.num-steps-per-env': str(ROLLOUT_STEPS),
        '--agent.algorithm.rollout-chunks': str(ROLLOUT_CHUNKS),
        '--agent.algorithm.gradient-accumulation-steps': str(GRADIENT_ACCUMULATION_STEPS),
        '--agent.algorithm.learning-rate': str(LEARNING_RATE),
        '--agent.algorithm.encoder-learning-rate': str(ENCODER_LEARNING_RATE),
        '--agent.algorithm.min-learning-rate': str(MIN_LEARNING_RATE),
        '--agent.algorithm.max-learning-rate': str(MAX_LEARNING_RATE),
        '--agent.algorithm.desired-kl': str(DESIRED_KL),
        '--agent.algorithm.entropy-coef': str(ENTROPY_COEF),
        '--agent.algorithm.temperature': str(HIM_TEMPERATURE),
        '--agent.algorithm.swap-loss-coef': str(SWAP_LOSS_COEF),
        '--agent.algorithm.estimation-loss-coef': str(ESTIMATION_LOSS_COEF),
        '--agent.algorithm.aux-obs-group': AUX_OBS_GROUP,
        '--agent.algorithm.aux-loss-coef': str(AUX_LOSS_COEF),
        '--agent.algorithm.resume-kl-grace-iters': str(RESUME_KL_GRACE_ITERS),
        '--agent.algorithm.actor-mirror-loss-coef': str(ACTOR_MIRROR_LOSS_COEF),
        '--agent.algorithm.actor-mirror-chunk-size': str(ACTOR_MIRROR_CHUNK_SIZE),
        '--agent.algorithm.actor-mirror-phase-negate': str(ACTOR_MIRROR_PHASE_NEGATE),
        '--agent.algorithm.actor-mirror-warmup-iters': str(ACTOR_MIRROR_WARMUP_ITERS),
        '--agent.algorithm.kl-adapt-scope': KL_ADAPT_SCOPE,
        '--agent.algorithm.source-encoder.hidden-dims': '(' + ','.join(str(x) for x in SOURCE_ENCODER_HIDDEN_DIMS) + ')',
        '--agent.algorithm.source-encoder.decouple-velocity-estimator': str(SOURCE_ENCODER_DECOUPLE_VELOCITY),
        '--agent.algorithm.source-encoder.velocity-conv-channels': str(VELOCITY_CONV_CHANNELS),
        '--agent.algorithm.source-encoder.velocity-conv-dilations': '(' + ','.join(str(x) for x in VELOCITY_CONV_DILATIONS) + ')',
        '--agent.algorithm.source-encoder.velocity-hidden-dims': '(' + ','.join(str(x) for x in VELOCITY_HIDDEN_DIMS) + ')',
        '--agent.algorithm.source-encoder.aux-state-dim': str(AUX_STATE_DIM),
        '--agent.algorithm.source-encoder.aux-hidden-dims': '(' + ','.join(str(x) for x in AUX_HIDDEN_DIMS) + ')',
        '--agent.algorithm.source-encoder.actor-temporal-channels': str(ACTOR_TEMPORAL_CHANNELS),
        '--agent.algorithm.source-encoder.actor-temporal-dim': str(ACTOR_TEMPORAL_DIM),
        '--agent.algorithm.source-encoder.actor-temporal-mode': ACTOR_TEMPORAL_MODE,
        '--agent.algorithm.source-encoder.actor-temporal-layernorm': str(ACTOR_TEMPORAL_LAYERNORM),
        '--total-iterations': str(target), '--agent.max-iterations': str(target),
        '--agent.run-name': name, '--agent.resume': str(checkpoint is not None),
        '--log-root': str(root / 'logs/rsl_rl'),
        '--run-directory-file': str(output / 'run_directory.json'),
        '--env.sim.nan-guard.output-dir': str(root / 'artifacts/nan_debug' / name),
    })
    if checkpoint is not None:
        flags['--checkpoint-file'] = str(checkpoint)
    return [sys.executable, '-u', '-m', 'scripts.train', 'Unitree-Go2-HIM-LP-ACRL',
            *(part for pair in flags.items() for part in pair)]


def capture_configuration(argv):
    """CPU-only real Tyro/registry parse, ending before any environment exists."""
    import scripts.train as train
    from src.experiment_control.blind_training import validate_blind_actor_config
    from src.tasks.velocity.mdp.lp_acrl import task_catalogue, command_tasks, terrain_names
    captured = []
    old_argv, old_launch = sys.argv, train.launch_training
    try:
        train.launch_training = lambda task_id, args: captured.append(args)
        sys.argv = ['scripts/train.py', *argv[4:]]
        train.main()
    finally:
        sys.argv, train.launch_training = old_argv, old_launch
    if len(captured) != 1:
        raise ValueError('Expected exactly one real CLI configuration')
    args = captured[0]
    train.apply_him_reward_profile(args.env, args.reward_profile)
    cfg, agent = args.env, args.agent
    pair = (cfg.scene.num_envs, agent.algorithm.num_mini_batches)
    if (pair not in CAPACITY_CASES or cfg.lp_acrl.terrain_profile != 'complete_v1'
            or cfg.lp_acrl.command_profile != 'tracking_v1_3_intent'
            or cfg.lp_acrl.terrain_representation != 'bank' or cfg.lp_acrl.patch_size != 128.
            or cfg.lp_acrl.sampling != 'adaptive' or cfg.lp_acrl.use_epte_sp is not True
            or len(task_catalogue(cfg.lp_acrl.levels, commands=command_tasks(cfg.lp_acrl),
                                  terrains=terrain_names(cfg.lp_acrl))) != 1701
            or args.reward_profile != REWARD_PROFILE or agent.logger != 'tensorboard'
            or cfg.commands['twist'].preparation_seconds != (.5, 1.5)
            or cfg.terrain_ray_bvh_leaf_size not in (8, 32) or cfg.terminate_body_ground_contact is not True
            or agent.num_steps_per_env != ROLLOUT_STEPS or agent.algorithm.num_learning_epochs != EPOCHS
            or agent.algorithm.rollout_chunks != ROLLOUT_CHUNKS
            or agent.algorithm.gradient_accumulation_steps != GRADIENT_ACCUMULATION_STEPS
            or pair[0] * ROLLOUT_STEPS * ROLLOUT_CHUNKS // pair[1] != MINIBATCH_SAMPLES
            or agent.algorithm.actor_mirror_loss_coef != ACTOR_MIRROR_LOSS_COEF
            or agent.algorithm.actor_mirror_chunk_size != ACTOR_MIRROR_CHUNK_SIZE
            or bool(agent.algorithm.actor_mirror_phase_negate) != ACTOR_MIRROR_PHASE_NEGATE
            or agent.algorithm.actor_mirror_warmup_iters != ACTOR_MIRROR_WARMUP_ITERS
            or cfg.observations['actor'].history_length != ACTOR_HISTORY_LENGTH
            or bool(cfg.enable_aux_terrain_state) != ENABLE_AUX_TERRAIN_STATE
            or bool('aux_state' in cfg.observations) != ENABLE_AUX_TERRAIN_STATE
            or (
                ENABLE_AUX_TERRAIN_STATE
                and (
                    'knee_height_scaled' not in cfg.observations['critic'].terms
                    or 'terrain_plane_body' not in cfg.observations['critic'].terms
                )
            )
            or tuple(cfg.events['foot_friction'].params['ranges']) != FOOT_FRICTION_RANGE
            or cfg.episode_length_s != EPISODE_LENGTH_S
            or tuple(cfg.events['push_robot'].interval_range_s) != PUSH_INTERVAL_S
            or set(cfg.events['push_robot'].params['velocity_range']) != (
                {'x', 'y'} if PUSH_PLANAR_ONLY else {'x', 'y', 'z', 'roll', 'pitch', 'yaw'}
            )
            or cfg.lp_acrl.task_prior_profile != TASK_PRIOR_PROFILE
            or cfg.lp_acrl.window_size != LP_WINDOW_SIZE
            or cfg.lp_acrl.temperature != LP_TEMPERATURE
            or cfg.lp_acrl.reference_mix_ratio != LP_REFERENCE_MIX_RATIO
            or agent.algorithm.encoder_learning_rate != ENCODER_LEARNING_RATE
            or agent.algorithm.min_learning_rate != MIN_LEARNING_RATE
            or agent.algorithm.max_learning_rate != MAX_LEARNING_RATE
            or agent.algorithm.desired_kl != DESIRED_KL
            or agent.algorithm.entropy_coef != ENTROPY_COEF
            or agent.algorithm.temperature != HIM_TEMPERATURE
            or agent.algorithm.swap_loss_coef != SWAP_LOSS_COEF
            or agent.algorithm.estimation_loss_coef != ESTIMATION_LOSS_COEF
            or agent.algorithm.aux_obs_group != AUX_OBS_GROUP
            or agent.algorithm.aux_loss_coef != AUX_LOSS_COEF
            or agent.algorithm.resume_kl_grace_iters != RESUME_KL_GRACE_ITERS
            or agent.algorithm.kl_adapt_scope != KL_ADAPT_SCOPE
            or agent.algorithm.learning_rate != LEARNING_RATE
            or not (MIN_LEARNING_RATE <= agent.algorithm.learning_rate <= MAX_LEARNING_RATE)
            or tuple(agent.algorithm.source_encoder.hidden_dims) != SOURCE_ENCODER_HIDDEN_DIMS
            or bool(agent.algorithm.source_encoder.decouple_velocity_estimator) != SOURCE_ENCODER_DECOUPLE_VELOCITY
            or agent.algorithm.source_encoder.velocity_conv_channels != VELOCITY_CONV_CHANNELS
            or tuple(agent.algorithm.source_encoder.velocity_conv_dilations) != VELOCITY_CONV_DILATIONS
            or tuple(agent.algorithm.source_encoder.velocity_hidden_dims) != VELOCITY_HIDDEN_DIMS
            or agent.algorithm.source_encoder.aux_state_dim != AUX_STATE_DIM
            or tuple(agent.algorithm.source_encoder.aux_hidden_dims) != AUX_HIDDEN_DIMS
            or agent.algorithm.source_encoder.actor_temporal_channels != ACTOR_TEMPORAL_CHANNELS
            or agent.algorithm.source_encoder.actor_temporal_dim != ACTOR_TEMPORAL_DIM
            or agent.algorithm.source_encoder.actor_temporal_mode != ACTOR_TEMPORAL_MODE
            or bool(agent.algorithm.source_encoder.actor_temporal_layernorm) != ACTOR_TEMPORAL_LAYERNORM
            or tuple(cfg.lp_acrl.command_reference) != COMMAND_REFERENCE
            or agent.clip_actions != 100.
            or args.enable_nan_guard is not True or cfg.sim.nan_guard.buffer_size != 200
            or cfg.sim.nan_guard.max_envs_to_dump != 5):
        raise ValueError('Full-terrain accuracy recipe differs')
    validate_blind_actor_config(cfg)
    cfg.sim.nan_guard.enabled = True
    cfg.seed = cfg.scene.terrain.terrain_generator.seed = agent.seed
    cfg.validate_task_geometry()
    return args


def summarize_capacity(num_envs, mini_batches, times, samples):
    if (num_envs, mini_batches) not in CAPACITY_CASES or len(times) != CAPACITY_UPDATES:
        raise ValueError('Incomplete full-update capacity measurement')
    if any(not math.isfinite(x) or x <= 0 for x in times):
        raise ValueError('Invalid update time')
    if len(samples) < 24 or any(len(row) != 3 for row in samples):
        raise ValueError('Missing GPU utilization/memory telemetry')
    used, total = [r[1] for r in samples], {r[2] for r in samples}
    if len(total) != 1 or max(used) <= 0 or min(total) - max(used) < 512:
        raise ValueError('Measured GPU memory headroom is insufficient')
    steady = times[WARMUP_UPDATES:]
    median = statistics.median(steady)
    return dict(num_envs=num_envs, mini_batches=mini_batches, measured_updates=len(steady),
                median_update_seconds=median,
                update_seconds_p90=statistics.quantiles(steady, n=10, method='inclusive')[8],
                environment_steps_per_second=num_envs * ROLLOUT_STEPS * ROLLOUT_CHUNKS / median,
                peak_mib=max(used), headroom_mib=min(total)-max(used),
                gpu_utilization_mean=sum(r[0] for r in samples)/len(samples))


def select_capacity(rows):
    if {(r['num_envs'], r['mini_batches']) for r in rows} != set(CAPACITY_CASES) or len(rows) != len(CAPACITY_CASES):
        raise ValueError('Every declared capacity case must succeed; no silent fallback')
    if any(not math.isfinite(r['environment_steps_per_second']) or r['environment_steps_per_second'] <= 0
           or r['measured_updates'] != CAPACITY_UPDATES-WARMUP_UPDATES or r['headroom_mib'] < 512 for r in rows):
        raise ValueError('Unadmitted capacity row')
    return max(rows, key=lambda r: r['environment_steps_per_second'])
