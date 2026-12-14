"""CPU verification suite for Stage 3A Skill #2 drop-down recovery & Stage I takeover."""

from __future__ import annotations

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
import tempfile
from unittest import mock

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import numpy as np
import pytest
import torch

from scripts import node224_ctl as ctl
from scripts.eval_skill2_takeover import verify_compiled_drop_raycasts
import src.tasks
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.drop_mdp import (
  DropRecoveryCommand,
  drop_completed_timeout,
  drop_privileged_state,
  drop_recovery_terrain_levels,
  out_of_drop_corridor,
)
from src.tasks.blind_parkour.drop_terrains import drop_height_for_difficulty
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_drop_recovery_env_cfg
from src.tasks.blind_parkour.takeover import (
  DropTakeoverControllerConfig,
  MODE_BLENDING,
  MODE_DROP,
  MODE_SKILL0_ACTIVE,
  ProprioceptiveDropTakeoverController,
  Stage1DropAcceptanceConfig,
  evaluate_stage1_drop_trace,
  summarize_stage1_drop_trials,
)
from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner


REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_7_0_ckpt() -> Path:
  for candidate in (
    REPO_ROOT / "sim2sim" / "staging" / "7.0_model_3000" / "model_3000.pt",
    REPO_ROOT
    / "logs"
    / "rsl_rl"
    / "go2_him"
    / "2026-12-02_22-39-12_him_blind_7_0_v7_0_main_env4096_seed42"
    / "model_3000.pt",
  ):
    if candidate.is_file():
      return candidate
  return REPO_ROOT / "sim2sim" / "staging" / "7.0_model_3000" / "model_3000.pt"


STAGING_7_0_CKPT = _resolve_7_0_ckpt()


def test_drop_height_curriculum_curve() -> None:
  assert drop_height_for_difficulty(0.0) == pytest.approx(0.12)
  assert drop_height_for_difficulty(0.65) == pytest.approx(0.35)
  assert drop_height_for_difficulty(1.0) == pytest.approx(0.50)

  samples = [drop_height_for_difficulty(d) for d in np.linspace(0.0, 1.0, 21)]
  assert all(b >= a for a, b in zip(samples, samples[1:]))

  with pytest.raises(ValueError, match="max_height_m"):
    drop_height_for_difficulty(0.5, min_height_m=0.50, max_height_m=0.35)


def test_blind_drop_recovery_registration_and_strict_blindness() -> None:
  src.tasks.register_tasks()
  env_cfg = load_env_cfg("Unitree-Go2-Blind-Drop-Recovery")
  play_cfg = load_env_cfg("Unitree-Go2-Blind-Drop-Recovery", play=True)
  rl_cfg = load_rl_cfg("Unitree-Go2-Blind-Drop-Recovery")

  assert not hasattr(env_cfg, "lp_acrl")
  assert not hasattr(play_cfg, "lp_acrl")
  assert env_cfg.observations["actor"].history_length == 24
  assert "drop_privileged_state" in env_cfg.observations["critic"].terms
  assert "drop_privileged_state" not in env_cfg.observations["actor"].terms
  assert "aux_state" in env_cfg.observations
  assert rl_cfg.algorithm.aux_obs_group == "aux_state"
  assert tuple(rl_cfg.algorithm.target_encoder.hidden_dims) == (128, 64)
  assert rl_cfg.algorithm.target_encoder.aux_state_dim == 0
  assert rl_cfg.algorithm.source_encoder.aux_state_dim == 16

  assert len(validate_blind_actor_config(env_cfg)) == 7

  leaky = deepcopy(env_cfg)
  leaky.observations["actor"].terms["leak"] = ObservationTermCfg(
    func=drop_privileged_state,
    params={"command_name": "twist"},
  )
  with pytest.raises(RuntimeError, match="unapproved sensor/function"):
    validate_blind_actor_config(leaky)


def test_compiled_drop_env_raycasts_warm_start_and_mdp_semantics() -> None:
  src.tasks.register_tasks()
  cfg = unitree_go2_blind_drop_recovery_env_cfg(
    play=False,
    eval_heights_m=(0.35, 0.50),
    seed=42,
  )
  cfg.scene.num_envs = 4
  cfg.curriculum = {
    "terrain_levels": load_env_cfg("Unitree-Go2-Blind-Drop-Recovery").curriculum[
      "terrain_levels"
    ]
  }
  rl_cfg = load_rl_cfg("Unitree-Go2-Blind-Drop-Recovery")
  rl_cfg.logger = "tensorboard"

  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    ray_checks = verify_compiled_drop_raycasts(env, [0.35, 0.50])
    assert [round(c["ray_launch_height_m"], 4) for c in ray_checks] == [0.35, 0.50]
    assert all(abs(c["ray_landing_height_m"]) < 1e-4 for c in ray_checks)

    vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    obs, _ = vec_env.reset()
    assert tuple(obs["actor"].shape) == (4, 24, 47)
    assert tuple(obs["critic"].shape) == (4, 273)
    assert tuple(obs["aux_state"].shape) == (4, 16)
    assert tuple(obs["target_encoder"].shape) == (4, 45)
    assert tuple(obs["velocity"].shape) == (4, 3)
    for group_tensor in obs.values():
      assert torch.isfinite(group_tensor).all()

    # Elevated spawn must have zero initial upper-body contacts.
    base_sensor = env.scene["base_ground_touch"].data
    thigh_sensor = env.scene["thigh_ground_touch"].data
    assert not bool((base_sensor.found > 0).any())
    assert not bool((thigh_sensor.found > 0).any())

    assert STAGING_7_0_CKPT.is_file(), f"Missing staging checkpoint: {STAGING_7_0_CKPT}"
    ckpt_pkg = torch.load(STAGING_7_0_CKPT, map_location="cpu", weights_only=False)
    with tempfile.TemporaryDirectory() as tmp:
      runner = VelocityOnPolicyRunner(vec_env, asdict(rl_cfg), log_dir=tmp, device="cpu")
      assert runner.alg.critic.mlp[0].weight.shape == (512, 273)
      runner.load_warm_start(str(STAGING_7_0_CKPT), load_critic=False)
      assert runner.current_learning_iteration == 0
      assert runner.alg._kl_grace_remaining == 16
      assert torch.equal(
        runner.alg.actor.source_encoder.mlp[0].weight.cpu(),
        ckpt_pkg["actor_state_dict"]["source_encoder.mlp.0.weight"].cpu(),
      )
      assert torch.equal(
        runner.alg.target_encoder.mlp[0].weight.cpu(),
        ckpt_pkg["target_encoder_state_dict"]["mlp.0.weight"].cpu(),
      )
      assert torch.equal(runner.alg.prototypes.cpu(), ckpt_pkg["prototypes"].cpu())

      obs_after = vec_env.get_observations()
      with torch.inference_mode():
        actions = runner.alg.get_policy()(obs_after)
      assert tuple(actions.shape) == (4, 12)
      assert torch.isfinite(actions).all()

    next_obs, rewards, dones, _ = vec_env.step(actions)
    assert torch.isfinite(next_obs["actor"]).all()
    assert torch.isfinite(rewards).all()
    assert dones.shape == (4,)

    # Verify slice-safe curriculum and timeout vs corridor behavior when landed.
    curr_metrics = drop_recovery_terrain_levels(env, slice(None))
    assert "mean_drop_height_m" in curr_metrics
    assert torch.isfinite(curr_metrics["mean_drop_height_m"])

    cmd = env.command_manager.get_term("twist")
    assert isinstance(cmd, DropRecoveryCommand)
    cmd.ever_landed[:] = True
    cmd.completed[:] = True
    cmd.landing_hold_s[:] = 2.0
    assert bool(drop_completed_timeout(env).all())

    robot = env.scene["robot"]
    pos_save = robot.data.root_link_pose_w.clone()
    pos_save[:, 0] = cmd.landing_end_x_w - 0.10
    pos_save[:, 1] = env.scene.terrain.env_origins[:, 1]
    robot.write_root_link_pose_to_sim(pos_save)
    assert not bool(out_of_drop_corridor(env).any())
    assert bool(drop_completed_timeout(env).all())
  finally:
    env.close()


def _make_synthetic_drop_trace(
  *,
  t_steps: int = 240,
  step_dt: float = 0.02,
  edge_x: float = 2.2,
  drop_h: float = 0.50,
  land_step: int = 52,
  blend_start: int = 58,
  blend_end: int = 67,
  tilt_during_handover_deg: float = 6.0,
  upper_contact_val: float = 0.0,
  vx_val: float = 0.65,
  cmd_vx_val: float = 0.65,
) -> dict[str, object]:
  mode = np.zeros(t_steps, dtype=np.int64)
  mode[blend_start:blend_end] = MODE_BLENDING
  mode[blend_end:] = MODE_SKILL0_ACTIVE

  steps = np.arange(t_steps)
  root_x = np.where(
    steps >= land_step,
    (edge_x + 0.35) + (steps - land_step) * 0.013,
    1.6 + steps * 0.014,
  )
  root_z = np.where(steps >= land_step, 0.30, drop_h + 0.30)
  upright = np.full(t_steps, math.cos(math.radians(5.0)))
  upright[blend_start : blend_end + 1] = math.cos(math.radians(tilt_during_handover_deg))
  return {
    "root_x_m": root_x,
    "root_y_m": np.zeros(t_steps),
    "root_z_m": root_z,
    "upright_z": upright,
    "vx_mps": np.full(t_steps, vx_val),
    "cmd_vx_mps": np.full(t_steps, cmd_vx_val),
    "upper_contact_n": np.full(t_steps, upper_contact_val),
    "mode": mode,
    "edge_x_m": edge_x,
    "drop_height_m": drop_h,
    "landing_z_m": 0.0,
    "origin_y_m": 0.0,
    "deck_half_y_m": 1.3,
    "step_dt": step_dt,
  }


def test_drop_takeover_controller_and_trace_verifier() -> None:
  default_drop_cfg = DropTakeoverControllerConfig()
  assert default_drop_cfg.arm_max_loaded_feet == -1
  assert default_drop_cfg.confirm_steps == 10
  assert default_drop_cfg.confirm_max_tilt_deg == pytest.approx(10.0)
  ctrl_cfg = DropTakeoverControllerConfig(
    step_dt=0.02,
    handover_window_s=0.20,
    min_drop_time_s=0.20,
    confirm_steps=3,
  )
  ctrl = ProprioceptiveDropTakeoverController(2, device="cpu", cfg=ctrl_cfg)
  a2 = torch.ones(2, 12) * 1.0
  a0 = torch.ones(2, 12) * -1.0

  grav_flat = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
  grav_trot = torch.tensor(
    [
      [math.sin(math.radians(6.0)), 0.0, -math.cos(math.radians(6.0))],
      [math.sin(math.radians(6.0)), 0.0, -math.cos(math.radians(6.0))],
    ]
  )
  gyro_calm = torch.zeros(2, 3)
  aux_flat = torch.zeros(2, 16)
  aux_flat[:, 0:4] = 1.0  # all 4 feet loaded, zero clearance

  aux_trot = torch.zeros(2, 16)
  aux_trot[0, 0:4] = torch.tensor([1.0, 0.0, 0.0, 1.0])
  aux_trot[1, 0:4] = torch.tensor([1.0, 0.0, 0.0, 0.0])
  aux_trot[:, 4:8] = 0.20

  # Pre-drop walk & flat diagonal trotting stay in MODE_DROP without false-arming.
  for _ in range(10):
    act = ctrl.step(
      projected_gravity_b=grav_trot,
      base_ang_vel_b=gyro_calm,
      pred_aux_state=aux_trot,
      a_skill2=a2,
      a_skill0=a0,
    )
    assert not bool(ctrl.drop_event_seen.any())
    assert torch.all(ctrl.mode == MODE_DROP)
    assert torch.allclose(act, a2)

  for _ in range(5):
    act = ctrl.step(
      projected_gravity_b=grav_flat,
      base_ang_vel_b=gyro_calm,
      pred_aux_state=aux_flat,
      a_skill2=a2,
      a_skill0=a0,
    )
    assert not bool(ctrl.drop_event_seen.any())
    assert torch.all(ctrl.mode == MODE_DROP)
    assert torch.allclose(act, a2)

  # Unweighting / airborne drop event on env 0 only (<=2 loaded feet + high foot clearance).
  aux_air = aux_flat.clone()
  aux_air[0, 0:4] = 0.0
  aux_air[0, 4:8] = 0.85
  ctrl.step(
    projected_gravity_b=grav_flat,
    base_ang_vel_b=gyro_calm,
    pred_aux_state=aux_air,
    a_skill2=a2,
    a_skill0=a0,
  )
  assert bool(ctrl.drop_event_seen[0]) and not bool(ctrl.drop_event_seen[1])

  modes_env0: list[int] = []
  for _ in range(14):
    act = ctrl.step(
      projected_gravity_b=grav_flat,
      base_ang_vel_b=gyro_calm,
      pred_aux_state=aux_flat,
      a_skill2=a2,
      a_skill0=a0,
    )
    modes_env0.append(int(ctrl.mode[0].item()))
    assert int(ctrl.mode[1].item()) == MODE_DROP

  assert MODE_BLENDING in modes_env0
  assert modes_env0[-1] == MODE_SKILL0_ACTIVE
  assert torch.allclose(act[0], a0[0])
  dur_steps = int((ctrl.handover_complete_step[0] - ctrl.handover_start_step[0]).item())
  assert dur_steps * ctrl_cfg.step_dt <= ctrl_cfg.handover_window_s + 1e-6

  accept_cfg = Stage1DropAcceptanceConfig()
  v_pass = evaluate_stage1_drop_trace(_make_synthetic_drop_trace(), accept_cfg)
  assert v_pass["passed"] is True
  assert v_pass["landed"] is True
  summary = summarize_stage1_drop_trials([v_pass], accept_cfg)
  assert summary["passes_gate"] is True

  v_never = evaluate_stage1_drop_trace(_make_synthetic_drop_trace(land_step=1000), accept_cfg)
  assert "never_landed" in v_never["failures"]

  v_premature = evaluate_stage1_drop_trace(
    _make_synthetic_drop_trace(land_step=75, blend_start=58, blend_end=67), accept_cfg
  )
  assert "premature_handover" in v_premature["failures"]

  v_slow = evaluate_stage1_drop_trace(
    _make_synthetic_drop_trace(blend_start=58, blend_end=73), accept_cfg
  )
  assert "handover_window_exceeded" in v_slow["failures"]

  v_tilt = evaluate_stage1_drop_trace(
    _make_synthetic_drop_trace(tilt_during_handover_deg=25.0), accept_cfg
  )
  assert "handover_tilt_exceeded" in v_tilt["failures"]

  v_contact = evaluate_stage1_drop_trace(
    _make_synthetic_drop_trace(upper_contact_val=4.0), accept_cfg
  )
  assert "upper_contact" in v_contact["failures"]


def test_node224_ctl_multi_task_support() -> None:
  parser = ctl.build_parser()
  parsed = parser.parse_args(
    [
      "start",
      "--job-id",
      "skill2_test",
      "--task",
      "Unitree-Go2-Blind-Drop-Recovery",
      "--version",
      "s2",
      "--total-iterations",
      "3001",
      "--no-warm-start-load-critic",
    ]
  )
  assert parsed.task == "Unitree-Go2-Blind-Drop-Recovery"
  assert parsed.reward_profile is None
  assert parsed.warm_start_load_critic is False

  with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    ws_ckpt = root / "model_3000.pt"
    ws_ckpt.write_bytes(b"ws-bytes")
    resume_ckpt = root / "model_100.pt"
    resume_ckpt.write_bytes(b"resume-bytes")
    resume_sha = ctl.sha256_file(resume_ckpt)

    state = root / "state"
    (state / "logs").mkdir(parents=True)
    mgr = ctl.Node224StateManager(
      repo_root=REPO_ROOT, state_dir=state, python_bin=Path("/usr/bin/python3")
    )
    gpu_idle = {
      "gpus": [{"name": "RTX 5060 Ti", "memory_used_mib": 150, "memory_total_mib": 16311, "utilization_pct": 0}],
      "compute_apps": [],
    }
    mem_ok = {"mem_total_mib": 15360, "mem_available_mib": 11000, "swap_total_mib": 35840, "swap_used_mib": 0}
    with mock.patch.object(ctl, "inspect_gpu", return_value=gpu_idle), \
         mock.patch.object(ctl, "inspect_host_memory", return_value=mem_ok), \
         mock.patch.object(mgr, "_spawn_detached", return_value=77777) as sp:
      res = mgr.start(
        job_id="skill2_test",
        version="s2",
        task_id="Unitree-Go2-Blind-Drop-Recovery",
        total_iterations=3001,
        warm_start_checkpoint=str(ws_ckpt),
        warm_start_load_critic=False,
      )

    spawn_cmd = sp.call_args[0][0]
    assert "Unitree-Go2-Blind-Drop-Recovery" in spawn_cmd
    assert "--reward-profile" not in spawn_cmd
    assert "--env.lp-acrl.sampling" not in spawn_cmd
    assert res["job"]["task_id"] == "Unitree-Go2-Blind-Drop-Recovery"
    idx_lc = spawn_cmd.index("--warm-start-load-critic")
    assert spawn_cmd[idx_lc + 1] == "False"
    assert "--warm-start-load-critic" not in res["job"]["base_flags"]

    # Simulate paused job & verify resume preserves task_id cleanly.
    res["job"]["status"] = "paused"
    res["job"]["pid"] = None
    ctl.write_json_atomic(mgr.active_job_file, res["job"])
    ctl.write_json_atomic(
      mgr.pause_state_file,
      {
        "status": "paused",
        "completed_updates": 100,
        "target_total_iterations": 3001,
        "checkpoint": str(resume_ckpt),
        "checkpoint_sha256": resume_sha,
      },
    )
    with mock.patch.object(ctl, "inspect_gpu", return_value=gpu_idle), \
         mock.patch.object(ctl, "inspect_host_memory", return_value=mem_ok), \
         mock.patch.object(mgr, "_spawn_detached", return_value=88888) as sp_res:
      mgr.resume()
    resume_cmd = sp_res.call_args[0][0]
    assert "Unitree-Go2-Blind-Drop-Recovery" in resume_cmd
    assert "--warm-start-checkpoint" not in resume_cmd
