"""Common explicit v2 training configuration; heavy dependencies imported lazily."""
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from src.experiment_control.him_interface_recipe import ACTION_CLIP, USE_EPTE_SCORE

# 2.14 retains the complete HIM objective and restores its declared action interface.
REWARD_PROFILE = 'paper_aligned'
BLIND_REWARD_PROFILES = ('paper_aligned', 'planar_v3', 'planar_v3_balanced_yaw', 'planar_v3_balanced_yaw_reciprocal_xy', 'planar_v3_balanced_yaw_swing_limit')
TERMINATE_BODY_GROUND_CONTACT = True
MINI_BATCHES = 8
ROLLOUT_STEPS = 24
EPOCHS = 5


def configuration(num_envs, output, seed=42):
    from mjlab.tasks.registry import load_rl_cfg
    from src.tasks import register_tasks
    from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
    from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile
    register_tasks()
    cfg = HIMloco_Go2_LPACRL_env_cfg()
    cfg = replace(cfg, terminate_body_ground_contact=TERMINATE_BODY_GROUND_CONTACT,
        lp_acrl=replace(cfg.lp_acrl, terrain_representation='bank',
        patch_size=128., command_profile='tracking_v1_1', initial_state_profile='terrain_poses_v1',
        temperature=.1, use_epte_sp=USE_EPTE_SCORE))
    cfg.scene.num_envs = num_envs
    cfg.seed = cfg.scene.terrain.terrain_generator.seed = seed
    cfg.sim.nan_guard.enabled = True
    cfg.sim.nan_guard.buffer_size = 200
    cfg.sim.nan_guard.output_dir = str(Path(output) / 'nan_guard')
    apply_him_reward_profile(cfg, REWARD_PROFILE)
    cfg.validate_task_geometry()
    agent = load_rl_cfg('Unitree-Go2-HIM-LP-ACRL')
    agent.seed = seed
    agent.clip_actions = ACTION_CLIP
    agent.num_steps_per_env = ROLLOUT_STEPS
    agent.algorithm.num_mini_batches = MINI_BATCHES
    agent.algorithm.num_learning_epochs = EPOCHS
    return cfg, agent


def validate_blind_actor_config(cfg):
    """Allow only known proprioceptive terms; function identity, not display labels."""
    from src.tasks.velocity import mdp
    # Function identities can come from mjlab's MDP namespace re-exports.
    phase_funcs = {mdp.phase_for_commanded_motion, mdp.adaptive_gait_phase}
    core = {mdp.builtin_sensor, mdp.projected_gravity, mdp.generated_commands,
            mdp.joint_pos_rel, mdp.joint_vel_rel, mdp.last_action}
    allowed = core | phase_funcs
    terms = cfg.observations['actor'].terms
    functions = {term.func for term in terms.values() if term is not None}
    if not functions <= allowed or len(functions) != 7 or len(functions & phase_funcs) != 1:
        raise RuntimeError('Actor observation includes an unapproved sensor/function')
    builtin_terms = [term for term in terms.values() if term is not None and term.func is mdp.builtin_sensor]
    if len(builtin_terms) != 1 or builtin_terms[0].params != {'sensor_name': 'robot/imu_ang_vel'}:
        raise RuntimeError('Only the angular-velocity IMU is allowed as actor builtin sensor')
    return {name: {'function':f'{term.func.__module__}.{term.func.__qualname__}',
                   'scale':term.scale} for name, term in terms.items() if term is not None}


def create_runner(num_envs, output, seed=42, *, agent_cfg=None, runtime_role='blind_v2_capacity_or_probe'):
    from src.mujoco_warp_runtime import configure_runtime, write_runtime_provenance
    configure_runtime()
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_runner_cls
    from mjlab.utils.os import dump_yaml
    from mjlab.utils.torch import configure_torch_backends
    from src.nan_diagnostics import install_nan_diagnostics
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance
    configure_torch_backends()
    runtime = write_runtime_provenance(Path(output)/'runtime.json', role=runtime_role)
    validate_runtime_provenance(runtime)
    cfg, agent = configuration(num_envs, output, seed)
    # Preserve a caller-supplied complete pre-construction configuration. Runner
    # construction consumes nested fields; never consume the caller's evidence.
    train_cfg = asdict(agent) if agent_cfg is None else deepcopy(agent_cfg)
    clip_actions = train_cfg['clip_actions']
    actor_inputs = validate_blind_actor_config(cfg)
    dump_yaml(Path(output)/'env.yaml', cfg)
    dump_yaml(Path(output)/'agent.yaml', agent if agent_cfg is None else train_cfg)
    env = ManagerBasedRlEnv(cfg, device='cuda:0')
    try:
        diagnostics = install_nan_diagnostics(env, task_id='Unitree-Go2-HIM-LP-ACRL', log_dir=output)
        if diagnostics is None:
            raise RuntimeError('Detailed NaN diagnostics must be enabled')
        wrapped = RslRlVecEnvWrapper(env, clip_actions=clip_actions)
        runner = load_runner_cls('Unitree-Go2-HIM-LP-ACRL')(wrapped, train_cfg, log_dir=None, device='cuda:0')
        diagnostics.bind_runner(runner)
        if wrapped.clip_actions != clip_actions:
            raise RuntimeError('Declared action interface differs from the actual wrapper')
        return env, wrapped, runner, actor_inputs
    except BaseException:
        env.close()
        raise
