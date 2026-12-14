"""Stage II-B Mixed-Regime Online DAgger distillation into one unified 6-skill blind policy."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

import argparse
import dataclasses
import json
import math
import signal
import time
from typing import Any, Sequence

import numpy as np
from tensordict import TensorDict
import torch

from mjlab.envs import ManagerBasedRlEnv
import src.tasks
from scripts.eval_stage2a_gauntlet import load_gauntlet_experts
from scripts.eval_stage2b_unified import evaluate_unified_policy_on_env
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_parkour_gauntlet_env_cfg
from src.tasks.blind_parkour.gauntlet_mdp import GauntletCommand
from src.tasks.blind_parkour.router import (
  UnifiedBlindParkourRouter,
  UnifiedRouterConfig,
)
from src.tasks.blind_parkour.unified_policy import (
  ParkourCommandHistory,
  SkillStratifiedReplayBuffer,
  UnifiedBlindParkourPolicy,
  query_staged_gauntlet_teacher,
  reshape_actor_obs,
  save_unified_parkour_checkpoint,
  stage2b_distillation_loss,
)
from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
from src.tasks.velocity.mdp.lp_acrl import LpAcrlConfig


def collect_locomotion_consolidation_buffer(
  *,
  skill0_actor: Any,
  hist_len: int,
  num_envs: int,
  num_steps: int,
  device: str,
  seed: int,
) -> dict[str, torch.Tensor]:
  """Phase 1: collect Stream B locomotion consolidation data on 7.1@200 complete_v1 LP-ACRL, then close env."""
  base_cfg = HIMloco_Go2_LPACRL_env_cfg(play=False)
  cfg = dataclasses.replace(
    base_cfg,
    lp_acrl=LpAcrlConfig(
      command_profile="tracking_v1_3_intent",
      use_epte_sp=True,
      sampling="adaptive",
      terrain_profile="complete_v1",
      terrain_representation="bank",
      initial_state_profile="terrain_poses_v1",
      task_prior_profile="benchmark_aligned_v7",
      reference_mix_ratio=0.12,
    ),
    terminate_body_ground_contact=True,
    command_preparation_seconds=(0.5, 1.5),
    terrain_ray_bvh_leaf_size=32,
    actor_history_length=int(hist_len),
    foot_friction_range=(0.54, 0.72),
    push_interval_s=(8.0, 12.0),
    push_planar_only=True,
    enable_aux_terrain_state=False,
  )
  cfg.scene.num_envs = int(num_envs)
  cfg.sim.nconmax = max(int(cfg.sim.nconmax or 0), 64)
  validate_blind_actor_config(cfg)

  n_stand_hint = max(1, int(round(0.15 * num_envs)))
  n_noisy = max(1, int(round(0.25 * num_envs)))
  noisy_start = max(n_stand_hint, num_envs - n_noisy)

  total_cap = int(num_envs) * int(num_steps)
  buf_obs = torch.empty((total_cap, hist_len, 47), dtype=torch.float16)
  buf_act = torch.empty((total_cap, 12), dtype=torch.float32)
  buf_vel = torch.empty((total_cap, 3), dtype=torch.float32)
  buf_aux = torch.empty((total_cap, 16), dtype=torch.float32)

  torch.manual_seed(int(seed))
  env = ManagerBasedRlEnv(cfg, device=device)
  written = 0
  t0 = time.monotonic()
  reset_steps = {int(num_steps) // 3, (2 * int(num_steps)) // 3} if int(num_steps) >= 60 else set()
  try:
    obs, _ = env.reset(seed=int(seed))
    with torch.no_grad():
      for step_idx in range(int(num_steps)):
        if step_idx in reset_steps:
          obs, _ = env.reset()
        obs_3d = reshape_actor_obs(obs["actor"], hist_len, 47)
        finite = torch.isfinite(obs_3d).reshape(num_envs, -1).all(dim=-1)
        vel_t, _, aux_t = skill0_actor.source_encoder.encode_all(obs_3d)
        act_t = skill0_actor(TensorDict({"actor": obs_3d}, batch_size=[num_envs]))

        if finite.any():
          idx = finite.nonzero(as_tuple=False).squeeze(-1)
          cnt = int(idx.numel())
          if written + cnt <= total_cap:
            buf_obs[written : written + cnt] = obs_3d[idx].detach().to("cpu", dtype=torch.float16)
            buf_act[written : written + cnt] = act_t[idx].detach().to("cpu", dtype=torch.float32)
            buf_vel[written : written + cnt] = vel_t[idx].detach().to("cpu", dtype=torch.float32)
            buf_aux[written : written + cnt] = aux_t[idx].detach().to("cpu", dtype=torch.float32)
            written += cnt

        act_exec = act_t.clone()
        act_exec[noisy_start:] = act_exec[noisy_start:] + 0.05 * torch.randn_like(act_exec[noisy_start:])
        obs, _, _, _, _ = env.step(act_exec)
  finally:
    env.close()
    if torch.cuda.is_available():
      torch.cuda.empty_cache()

  print(
    f"[Phase 1 Stream B] collected {written} locomotion samples "
    f"({num_envs} envs x {num_steps} steps) in {time.monotonic() - t0:.1f}s",
    flush=True,
  )
  return {
    "obs": buf_obs[:written],
    "act": buf_act[:written],
    "vel": buf_vel[:written],
    "aux": buf_aux[:written],
  }


def evaluate_locomotion_holdout(
  *,
  policy: UnifiedBlindParkourPolicy,
  stream_b: dict[str, torch.Tensor],
  device: str,
  sample_size: int = 8192,
) -> float:
  """Measure Action MSE on held-out Stream B locomotion samples without touching any env."""
  n_total = int(stream_b["obs"].shape[0])
  if n_total == 0:
    return 0.0
  idx = torch.linspace(0, n_total - 1, steps=min(sample_size, n_total), dtype=torch.long)
  was_training = policy.training
  policy.eval()
  sq_err = 0.0
  count = 0
  try:
    with torch.no_grad():
      for s in range(0, int(idx.numel()), 1024):
        sl = idx[s : s + 1024]
        obs_b = stream_b["obs"][sl].to(device, dtype=torch.float32)
        act_t = stream_b["act"][sl].to(device)
        act_s = policy.act(obs_b, None)
        sq_err += float(((act_s - act_t) ** 2).sum().item())
        count += int(act_t.numel())
  finally:
    if was_training:
      policy.train()
  return sq_err / max(1, count)


def _teacher_beta(round_idx: int) -> float:
  if round_idx < 15:
    return 1.0
  if round_idx < 65:
    frac = float(round_idx - 15) / 50.0
    return max(0.05, 0.9 * (1.0 - frac))
  return 0.0


def run_stage2b_training(
  *,
  skill_checkpoints: Sequence[Path],
  output_dir: Path,
  rounds: int,
  steps_per_round: int,
  gauntlet_envs: int,
  loco_envs: int,
  loco_steps: int,
  grad_steps_per_round: int,
  batch_size: int,
  eval_every: int,
  seed: int,
  device: str,
  preflight: bool,
) -> dict[str, Any]:
  src.tasks.register_tasks()
  torch.manual_seed(int(seed))
  np.random.seed(int(seed))

  output_dir = Path(output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  skill0_params_dir = Path(skill_checkpoints[0]).resolve().parent / "params"

  actors, hist_len, _metas = load_gauntlet_experts(skill_checkpoints, device=device)

  # Phase 1: Stream B locomotion buffer collected sequentially before creating gauntlet env.
  stream_b = collect_locomotion_consolidation_buffer(
    skill0_actor=actors[0],
    hist_len=hist_len,
    num_envs=loco_envs,
    num_steps=loco_steps,
    device=device,
    seed=seed,
  )
  n_b = int(stream_b["obs"].shape[0])

  # Phase 2: Online Parkour DAgger + Stream B consolidation.
  cfg = unitree_go2_blind_parkour_gauntlet_env_cfg(play=True, courses=("easy", "hard"), seed=int(seed))
  cfg.scene.num_envs = int(gauntlet_envs)
  cfg.sim.nconmax = max(int(cfg.sim.nconmax or 0), 64)
  validate_blind_actor_config(cfg)

  gauntlet_env = ManagerBasedRlEnv(cfg, device=device)
  pause_requested = {"flag": False}

  def _handle_sigusr1(_signum: int, _frame: Any) -> None:
    pause_requested["flag"] = True

  old_handler = signal.signal(signal.SIGUSR1, _handle_sigusr1)

  try:
    terrain = gauntlet_env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None
    cols = torch.arange(gauntlet_envs, device=device) % 2
    terrain.terrain_levels[:] = 0
    terrain.terrain_types[:] = cols
    terrain.env_origins[:] = terrain.terrain_origins[0, cols]

    obs, _ = gauntlet_env.reset()
    cmd = gauntlet_env.command_manager.get_term("twist")
    assert isinstance(cmd, GauntletCommand)
    cmd._refresh_env_gauntlet_cache(torch.arange(gauntlet_envs, device=device))

    robot = gauntlet_env.scene["robot"]
    step_dt = float(gauntlet_env.step_dt)
    router = UnifiedBlindParkourRouter(gauntlet_envs, device=device, cfg=UnifiedRouterConfig(step_dt=step_dt))
    student_cmd_hist = ParkourCommandHistory(gauntlet_envs, history_length=hist_len, device=device)
    student = UnifiedBlindParkourPolicy.from_skill0_actor(actors[0]).to(device)

    enc_params = [p for p in student.base_actor.source_encoder.parameters() if p.requires_grad]
    policy_params = [
      p
      for n, p in student.named_parameters()
      if p.requires_grad and not n.startswith("base_actor.source_encoder.")
    ]
    n_pol = sum(p.numel() for p in policy_params)
    n_enc = sum(p.numel() for p in enc_params)
    if n_pol < 100_000 or n_enc < 100_000:
      raise RuntimeError(f"Unexpected frozen student params: policy={n_pol}, enc={n_enc}")
    print(f"[Stage II-B] trainable params: policy={n_pol:,}, enc={n_enc:,}", flush=True)
    optimizer = torch.optim.AdamW(
      [
        {"params": policy_params, "lr": 3e-4, "weight_decay": 1e-4},
        {"params": enc_params, "lr": 1e-4, "weight_decay": 1e-4},
      ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
      optimizer, T_max=max(1, int(rounds) * int(grad_steps_per_round)), eta_min=1e-5
    )

    replay = SkillStratifiedReplayBuffer(
      capacities=(
        {b: 128 for b in range(7)}
        if preflight
        else {0: 80_000, 1: 50_000, 2: 50_000, 3: 50_000, 4: 50_000, 5: 50_000, 6: 50_000}
      ),
      history_length=hist_len,
    )

    bs_b = max(1, int(round(0.50 * batch_size)))
    bs_a = max(1, int(batch_size) - bs_b)

    use_teacher = torch.ones(gauntlet_envs, dtype=torch.bool, device=device)
    best_score: tuple[int, float] | None = None
    best_round = 0
    history: list[dict[str, Any]] = []
    start_t = time.monotonic()

    for r in range(int(rounds)):
      r_t0 = time.monotonic()
      beta = _teacher_beta(r)
      student.eval()

      with torch.no_grad():
        for _step in range(int(steps_per_round)):
          obs_3d = reshape_actor_obs(obs["actor"], hist_len, 47)
          student_cmd_hist.push(
            jump_active=cmd.jump_trigger_active,
            jump_gap_width_m=cmd.jump_gap_width_m,
            crawl_active=cmd.crawl_trigger_active,
            crawl_crouch_depth_m=cmd.crawl_crouch_depth_m,
          )
          act_t, t_info = query_staged_gauntlet_teacher(
            router=router,
            actors=actors,
            actor_hist=obs_3d,
            cmd=cmd,
            robot=robot,
          )
          act_s = student.act(obs_3d, student_cmd_hist.tensor)

          obs_keys = set(obs.keys())
          vel_tgt = obs["velocity"] if "velocity" in obs_keys else t_info["active_pred_vel"]
          aux_tgt = obs["aux_state"] if "aux_state" in obs_keys else t_info["active_pred_aux"]
          finite = (
            torch.isfinite(obs_3d).reshape(gauntlet_envs, -1).all(dim=-1)
            & torch.isfinite(act_t).all(dim=-1)
            & torch.isfinite(vel_tgt).all(dim=-1)
            & torch.isfinite(aux_tgt).all(dim=-1)
          )
          if finite.any():
            replay.add_batch(
              obs=obs_3d[finite],
              cmd=student_cmd_hist.tensor[finite],
              act=act_t[finite],
              vel=vel_tgt[finite],
              aux=aux_tgt[finite],
              skill_id=t_info["active_skill"][finite],
              blending=t_info["blending"][finite],
            )

          act_exec = torch.where(use_teacher.unsqueeze(-1), act_t, act_s)
          obs, _, terminated, truncated, _ = gauntlet_env.step(act_exec)
          done = terminated | truncated
          if done.any():
            done_ids = done.nonzero(as_tuple=False).squeeze(-1)
            router.reset(done_ids)
            student_cmd_hist.reset(done_ids)
            use_teacher[done_ids] = torch.rand((int(done_ids.numel()),), device=device) < beta

      # Mixed-regime DAgger optimization
      student.train()
      loss_acc = {"total": 0.0, "action": 0.0, "vel": 0.0, "aux": 0.0, "skill_cls": 0.0}
      all_params = policy_params + enc_params
      for _g in range(int(grad_steps_per_round)):
        samp_a = replay.sample_balanced(bs_a, device)
        idx_b = torch.randint(0, n_b, (bs_b,))
        obs_b = stream_b["obs"][idx_b].to(device, dtype=torch.float32)
        cmd_b = torch.zeros((bs_b, hist_len, 2), device=device, dtype=torch.float32)
        act_b = stream_b["act"][idx_b].to(device)
        vel_b = stream_b["vel"][idx_b].to(device)
        aux_b = stream_b["aux"][idx_b].to(device)
        sk_b = torch.zeros((bs_b,), device=device, dtype=torch.long)

        buckets_a = samp_a["bucket"]
        w_a = torch.full_like(samp_a["skill"], 1.5, dtype=torch.float32)
        w_a = torch.where(buckets_a == 0, torch.ones_like(w_a), w_a)
        w_a = torch.where((buckets_a == 1) | (buckets_a == 3), torch.full_like(w_a, 2.0), w_a)
        w_b = torch.full((bs_b,), 2.0, device=device, dtype=torch.float32)

        obs_mix = torch.cat((samp_a["obs"], obs_b), dim=0)
        cmd_mix = torch.cat((samp_a["cmd"], cmd_b), dim=0)
        act_mix = torch.cat((samp_a["act"], act_b), dim=0)
        vel_mix = torch.cat((samp_a["vel"], vel_b), dim=0)
        aux_mix = torch.cat((samp_a["aux"], aux_b), dim=0)
        sk_mix = torch.cat((samp_a["skill"], sk_b), dim=0)
        w_mix = torch.cat((w_a, w_b), dim=0)

        out = student.forward_all(obs_mix, cmd_mix, detach_encoder=True)
        loss, stats = stage2b_distillation_loss(
          outputs=out,
          target_act=act_mix,
          target_vel=vel_mix,
          target_aux=aux_mix,
          target_skill=sk_mix,
          action_weights=w_mix,
        )
        if not torch.isfinite(loss):
          raise RuntimeError(f"Non-finite loss at round {r + 1}: {stats}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()
        for k in loss_acc:
          loss_acc[k] += stats[k]

      for k in loss_acc:
        loss_acc[k] /= max(1, int(grad_steps_per_round))

      rec: dict[str, Any] = {
        "round": r + 1,
        "beta": round(beta, 3),
        "elapsed_s": round(time.monotonic() - start_t, 1),
        "round_s": round(time.monotonic() - r_t0, 2),
        "losses": {k: round(v, 5) for k, v in loss_acc.items()},
        "buckets": replay.bucket_sizes(),
      }

      is_eval_round = ((r + 1) % max(1, int(eval_every)) == 0) or (r + 1 == int(rounds))
      if is_eval_round:
        n_inline = min(4 if preflight else 64, gauntlet_envs)
        eval_res = evaluate_unified_policy_on_env(
          env=gauntlet_env,
          policy=student,
          courses=("easy", "hard"),
          hist_len=hist_len,
          num_eval_envs=n_inline,
          preflight=preflight,
        )
        loco_mse = evaluate_locomotion_holdout(policy=student, stream_b=stream_b, device=device)
        s = eval_res["summary"]
        by_course = s.get("by_course", {})
        easy_b = by_course.get("easy", {"passed": 0, "total": 0})
        hard_b = by_course.get("hard", {"passed": 0, "total": 0})
        fail_xs = [float(t["max_x_rel_m"]) for t in eval_res.get("trials", []) if not t.get("passed")]
        fail_x_med = round(float(np.median(fail_xs)), 2) if fail_xs else None
        rec["eval_passed"] = int(s["passed_count"])
        rec["eval_total"] = int(s["total"])
        rec["eval_easy"] = f"{int(easy_b['passed'])}/{int(easy_b['total'])}"
        rec["eval_hard"] = f"{int(hard_b['passed'])}/{int(hard_b['total'])}"
        rec["fail_x_med"] = fail_x_med
        rec["eval_mae"] = s["steady_vx_mae_mean"]
        rec["loco_mse"] = round(loco_mse, 6)

        ckpt_meta = {
          "round": r + 1,
          "eval_passed": int(s["passed_count"]),
          "eval_total": int(s["total"]),
          "eval_easy": rec["eval_easy"],
          "eval_hard": rec["eval_hard"],
          "fail_x_med": fail_x_med,
          "eval_mae": s["steady_vx_mae_mean"],
          "loco_mse": round(loco_mse, 6),
          "losses": rec["losses"],
        }
        save_unified_parkour_checkpoint(
          output_dir / f"model_round_{r + 1}.pt",
          student,
          meta=ckpt_meta,
          skill0_params_dir=skill0_params_dir,
        )
        tie = float(-(loco_mse + (s["steady_vx_mae_mean"] or 1.0)))
        cand_score = (int(s["passed_count"]), tie)
        if best_score is None or cand_score > best_score:
          best_score = cand_score
          best_round = r + 1
          save_unified_parkour_checkpoint(
            output_dir / "best_model.pt",
            student,
            meta=ckpt_meta,
            skill0_params_dir=skill0_params_dir,
          )

        # Reset continuous rollout state after inline eval so next round starts cleanly.
        terrain.terrain_levels[:] = 0
        terrain.terrain_types[:] = cols
        terrain.env_origins[:] = terrain.terrain_origins[0, cols]
        obs, _ = gauntlet_env.reset()
        cmd._refresh_env_gauntlet_cache(torch.arange(gauntlet_envs, device=device))
        router.reset()
        student_cmd_hist.reset()
        use_teacher.copy_(torch.rand((gauntlet_envs,), device=device) < _teacher_beta(r + 1))

      history.append(rec)
      msg = (
        f"[Round {r + 1:3d}/{rounds}] beta={beta:.2f} act={loss_acc['action']:.4f} "
        f"vel={loss_acc['vel']:.4f} aux={loss_acc['aux']:.4f} cls={loss_acc['skill_cls']:.4f} "
        f"dt={rec['round_s']:.1f}s buckets={list(rec['buckets'].values())}"
      )
      if is_eval_round:
        msg += (
          f" | INLINE_EVAL {rec['eval_passed']}/{rec['eval_total']} "
          f"easy={rec['eval_easy']} hard={rec['eval_hard']} fail_x_med={rec['fail_x_med']} "
          f"mae={rec['eval_mae']} loco_mse={rec['loco_mse']:.5f} (best=r{best_round})"
        )
      print(msg, flush=True)

      if pause_requested["flag"]:
        save_unified_parkour_checkpoint(
          output_dir / "paused_model.pt",
          student,
          meta={"round": r + 1, "paused": True},
          skill0_params_dir=skill0_params_dir,
        )
        print(f"[SIGUSR1] Gracefully paused at round {r + 1}", flush=True)
        break

    summary_payload = {
      "rounds_completed": len(history),
      "best_round": best_round,
      "best_passed": best_score[0] if best_score is not None else 0,
      "elapsed_s": round(time.monotonic() - start_t, 1),
      "history": history,
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    return summary_payload
  finally:
    signal.signal(signal.SIGUSR1, old_handler)
    gauntlet_env.close()


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--skill0-checkpoint", type=Path, required=True)
  parser.add_argument("--skill1-checkpoint", type=Path, required=True)
  parser.add_argument("--skill2-checkpoint", type=Path, required=True)
  parser.add_argument("--skill3-checkpoint", type=Path, required=True)
  parser.add_argument("--skill4-checkpoint", type=Path, required=True)
  parser.add_argument("--skill5-checkpoint", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--rounds", type=int, default=100)
  parser.add_argument("--steps-per-round", type=int, default=200)
  parser.add_argument("--gauntlet-envs", type=int, default=256)
  parser.add_argument("--loco-envs", type=int, default=512)
  parser.add_argument("--loco-steps", type=int, default=900)
  parser.add_argument("--grad-steps-per-round", type=int, default=200)
  parser.add_argument("--batch-size", type=int, default=1024)
  parser.add_argument("--eval-every", type=int, default=20)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--preflight", action="store_true")
  args = parser.parse_args(argv)

  ckpts = (
    args.skill0_checkpoint,
    args.skill1_checkpoint,
    args.skill2_checkpoint,
    args.skill3_checkpoint,
    args.skill4_checkpoint,
    args.skill5_checkpoint,
  )
  if args.preflight:
    run_stage2b_training(
      skill_checkpoints=ckpts,
      output_dir=args.output_dir,
      rounds=2,
      steps_per_round=10,
      gauntlet_envs=4,
      loco_envs=8,
      loco_steps=10,
      grad_steps_per_round=4,
      batch_size=16,
      eval_every=2,
      seed=args.seed,
      device=args.device,
      preflight=True,
    )
    print("STAGE2B_TRAIN_PREFLIGHT_OK")
    return 0

  run_stage2b_training(
    skill_checkpoints=ckpts,
    output_dir=args.output_dir,
    rounds=args.rounds,
    steps_per_round=args.steps_per_round,
    gauntlet_envs=args.gauntlet_envs,
    loco_envs=args.loco_envs,
    loco_steps=args.loco_steps,
    grad_steps_per_round=args.grad_steps_per_round,
    batch_size=args.batch_size,
    eval_every=args.eval_every,
    seed=args.seed,
    device=args.device,
    preflight=False,
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
