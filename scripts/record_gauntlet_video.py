"""Record uncut EGL verification video for Stage II-A 6-skill chained blind parkour gauntlet."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

import argparse
import json
import math
from typing import Any, Sequence

import imageio.v2 as imageio
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
import src.tasks
from scripts.eval_stage2a_gauntlet import (
  _sensor_max_force_n,
  load_gauntlet_experts,
  step_router_with_experts,
  verify_compiled_gauntlet_raycasts,
)
from scripts.record_parkour_takeover_video import (
  DEFAULT_FPS,
  DEFAULT_HEIGHT,
  DEFAULT_WIDTH,
  TITLE_CARD_SECONDS,
  _extract_foot_contacts,
  _load_font,
  _quat_to_roll_pitch_deg,
  composite_parkour_hud,
  render_title_card,
)
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_parkour_gauntlet_env_cfg
from src.tasks.blind_parkour.gauntlet_mdp import GauntletCommand
from src.tasks.blind_parkour.gauntlet_terrains import resolve_gauntlet_courses
from src.tasks.blind_parkour.router import (
  NUM_SKILLS,
  SKILL_LOCO,
  SKILL_NAMES,
  Stage2AGauntletAcceptanceConfig,
  UnifiedBlindParkourRouter,
  UnifiedRouterConfig,
  evaluate_stage2a_gauntlet_trace,
  summarize_stage2a_gauntlet_trials,
)
from src.tasks.blind_parkour.unified_policy import (
  ParkourCommandHistory,
  load_unified_parkour_policy,
)


def build_gauntlet_video_env_cfg(
  courses: Sequence[str] = ("easy", "hard"),
  *,
  seed: int = 42,
  width: int = DEFAULT_WIDTH,
  height: int = DEFAULT_HEIGHT,
  distance: float = 2.65,
  elevation: float = -16.0,
  azimuth: float = 115.0,
):
  """Configure 1-env tracking-camera render config for the compiled 6-skill gauntlet."""
  resolved = resolve_gauntlet_courses(courses)
  cfg = unitree_go2_blind_parkour_gauntlet_env_cfg(
    play=True,
    courses=tuple(s.name for s in resolved),
    seed=seed,
  )
  cfg.scene.num_envs = 1
  cfg.viewer.width = int(width)
  cfg.viewer.height = int(height)
  cfg.viewer.distance = float(distance)
  cfg.viewer.elevation = float(elevation)
  cfg.viewer.azimuth = float(azimuth)
  validate_blind_actor_config(cfg)
  return cfg


def record_gauntlet_video(
  *,
  skill_checkpoints: Sequence[Path] | None = None,
  unified_checkpoint: Path | None = None,
  courses: Sequence[str] = ("easy", "hard"),
  output_mp4: Path | None = None,
  device: str = "cpu",
  seed: int = 42,
  width: int = DEFAULT_WIDTH,
  height: int = DEFAULT_HEIGHT,
  fps: int = DEFAULT_FPS,
  distance: float = 2.65,
  elevation: float = -16.0,
  azimuth: float = 115.0,
  max_seconds: float | None = None,
  label: str | None = None,
  preflight: bool = False,
) -> dict[str, Any]:
  """Render uncut continuous 6-skill gauntlet episodes (`#5->#0->#1->#0->#2->#0->#3->#0->#4->#0`)."""
  src.tasks.register_tasks()
  resolved_courses = resolve_gauntlet_courses(courses)
  course_names = tuple(s.name for s in resolved_courses)
  is_unified = unified_checkpoint is not None
  if is_unified:
    unified_policy, u_hist_len, u_meta = load_unified_parkour_policy(unified_checkpoint, device=device)
    actors = None
    metas = None
  else:
    if skill_checkpoints is None or len(skill_checkpoints) != NUM_SKILLS:
      raise ValueError(f"Expected unified_checkpoint or {NUM_SKILLS} skill checkpoints (#0..#5)")
    unified_policy = None
    u_hist_len = 24
    u_meta = None
    actors, _hist_len, metas = load_gauntlet_experts(skill_checkpoints, device=device)

  cfg = build_gauntlet_video_env_cfg(
    course_names,
    seed=seed,
    width=width,
    height=height,
    distance=distance,
    elevation=elevation,
    azimuth=azimuth,
  )
  render_mode = None if preflight else "rgb_array"
  env = ManagerBasedRlEnv(cfg, device=device, render_mode=render_mode)

  run_label = label or ("stage2b_unified_gauntlet" if is_unified else "stage2a_gauntlet")
  tmp_mp4: Path | None = None
  writer = None
  frames_written = 0

  try:
    ray_checks = verify_compiled_gauntlet_raycasts(env, course_names)
    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None

    step_dt = float(env.step_dt)
    sim_hz = max(1, int(round(1.0 / step_dt)))
    render_stride = max(1, int(round(sim_hz / max(1, int(fps)))))
    title_frames = max(1, int(round(TITLE_CARD_SECONDS * fps)))
    default_max_steps = int(round((max_seconds or 68.0) / step_dt))
    max_steps = 25 if preflight else default_max_steps

    hud_font = _load_font(12)
    card_font = _load_font(20)

    if not preflight:
      assert output_mp4 is not None
      output_mp4.parent.mkdir(parents=True, exist_ok=True)
      tmp_mp4 = output_mp4.with_name(f".{output_mp4.stem}.tmp{output_mp4.suffix}")
      writer = imageio.get_writer(
        str(tmp_mp4),
        fps=int(fps),
        codec="libx264",
        macro_block_size=1,
        quality=7,
      )

    telemetry_ema_alpha = 0.25
    cmd_hist = ParkourCommandHistory(1, history_length=u_hist_len, device=device) if is_unified else None
    router = (
      None
      if is_unified
      else UnifiedBlindParkourRouter(
        1,
        device=device,
        cfg=UnifiedRouterConfig(step_dt=step_dt),
      )
    )
    accept_cfg = Stage2AGauntletAcceptanceConfig(courses=course_names, step_dt=step_dt)
    segment_reports: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []

    try:
      for col_idx, spec in enumerate(resolved_courses):
        terrain.terrain_levels[:] = 0
        terrain.terrain_types[:] = col_idx
        terrain.env_origins[:] = terrain.terrain_origins[0, col_idx]
        obs, _ = env.reset()
        cmd = env.command_manager.get_term("twist")
        assert isinstance(cmd, GauntletCommand)
        cmd._refresh_env_gauntlet_cache(torch.tensor([0], device=device))
        robot = env.scene["robot"]
        if is_unified:
          assert cmd_hist is not None
          cmd_hist.reset()
          ema_logits: torch.Tensor | None = None
          prev_skill = SKILL_LOCO
        else:
          assert router is not None
          router.reset()
          prev_skill = int(router.active_skill[0].item())

        course_tag = (
          f"{spec.name.upper()} (r={spec.init_roll_deg:.0f}deg "
          f"+{spec.platform_height_m:.2f}m/-{spec.drop_height_m:.2f}m/"
          f"gap{spec.gap_width_m:.2f}m/c{spec.crawl_clearance_m:.2f}m)"
        )
        if writer is not None:
          card = render_title_card(
            width,
            height,
            title=f"{run_label} | {spec.name.upper()} 6-SKILL GAUNTLET",
            subtitle=(
              f"{course_tag} | 100% blind 47x24 SINGLE POLICY (zero router)"
              if is_unified
              else f"{course_tag} | 100% blind 47x24 router"
            ),
            font=card_font,
          )
          for _ in range(title_frames):
            writer.append_data(card)
            frames_written += 1

        trace: dict[str, list[Any]] = {
          "root_x_m": [],
          "root_y_m": [],
          "root_z_m": [],
          "upright_z": [],
          "vx_mps": [],
          "cmd_vx_mps": [],
          "upper_contact_n": [],
          "skill_id": [],
          "blending": [],
        }
        transitions: list[dict[str, Any]] = []
        seg_frames = 0
        ended_reason = "horizon"

        origin_x = float(terrain.env_origins[0, 0].item())
        origin_y = float(terrain.env_origins[0, 1].item())
        corridor_hy = float(cmd.corridor_half_y[0].item())
        plat_x = float(cmd.plat_x_w[0].item())
        plat_z = float(cmd.plat_z_w[0].item())
        drop_x = float(cmd.drop_x_w[0].item())
        lower_z = float(cmd.lower_z_w[0].item())
        gap_end_x = float(cmd.gap_end_x_w[0].item())
        tun_end_x = float(cmd.tunnel_end_x_w[0].item())

        with torch.no_grad():
          for step in range(max_steps):
            if is_unified:
              assert unified_policy is not None and cmd_hist is not None
              cmd_hist.push(
                jump_active=cmd.jump_trigger_active,
                jump_gap_width_m=cmd.jump_gap_width_m,
                crawl_active=cmd.crawl_trigger_active,
                crawl_crouch_depth_m=cmd.crawl_crouch_depth_m,
              )
              out = unified_policy.forward_all(obs["actor"], cmd_hist.tensor, detach_encoder=True)
              action = out["action"]
              raw_logits = out["skill_logits"][0]
              ema_logits = (
                raw_logits.clone()
                if ema_logits is None
                else (1.0 - telemetry_ema_alpha) * ema_logits + telemetry_ema_alpha * raw_logits
              )
              skill_val = int(ema_logits.argmax(dim=-1).item())
              blend_val = False
              prev_val = prev_skill
            else:
              assert router is not None and actors is not None
              action, _diag = step_router_with_experts(
                router=router,
                actors=actors,
                actor_hist=obs["actor"],
                cmd=cmd,
                robot=robot,
              )
              skill_val = int(router.active_skill[0].item())
              blend_val = bool(router.blending[0].item())
              prev_val = int(router.prev_skill[0].item())

            root_pos = robot.data.root_link_pos_w[0].detach().cpu().numpy()
            up_z = float((-robot.data.projected_gravity_b[0, 2]).item())
            vx_val = float(robot.data.root_link_lin_vel_b[0, 0].item())
            cmd_vx_val = float(cmd.command[0, 0].item())
            upper_val = float(
              torch.maximum(
                _sensor_max_force_n(env, "base_ground_touch"),
                _sensor_max_force_n(env, "thigh_ground_touch"),
              )[0].item()
            )

            if skill_val != prev_skill:
              transitions.append(
                {
                  "step": step,
                  "t_s": round(step * step_dt, 2),
                  "x_rel_m": round(float(root_pos[0] - origin_x), 3),
                  "from": prev_skill,
                  "to": skill_val,
                }
              )
              prev_skill = skill_val

            trace["root_x_m"].append(float(root_pos[0]))
            trace["root_y_m"].append(float(root_pos[1]))
            trace["root_z_m"].append(float(root_pos[2]))
            trace["upright_z"].append(up_z)
            trace["vx_mps"].append(vx_val)
            trace["cmd_vx_mps"].append(cmd_vx_val)
            trace["upper_contact_n"].append(upper_val)
            trace["skill_id"].append(skill_val)
            trace["blending"].append(blend_val)

            if writer is not None and step % render_stride == 0:
              raw = env.render()
              if raw is not None:
                quat = robot.data.root_link_quat_w[0].detach().cpu().numpy()
                roll_deg, pitch_deg = _quat_to_roll_pitch_deg(quat)
                t_s = step * step_dt
                x_rel = float(root_pos[0] - origin_x)
                if is_unified:
                  mode_code = 2 if skill_val == SKILL_LOCO else 0
                  badge = f"UNIFIED (est: {SKILL_NAMES[skill_val]})"
                elif blend_val:
                  mode_code = 1
                  badge = f"BLEND: #{prev_val}->#{skill_val}"
                elif skill_val == SKILL_LOCO:
                  mode_code = 2
                  badge = f"ACTIVE: {SKILL_NAMES[skill_val]}"
                else:
                  mode_code = 0
                  badge = f"ACTIVE: {SKILL_NAMES[skill_val]}"

                top_line = (
                  f"{run_label} | {spec.name.upper()} | t={t_s:4.1f}s | "
                  f"vx={vx_val:+.2f}/{cmd_vx_val:+.2f} z={float(root_pos[2]):.2f}m"
                )
                bot_line = f"x={x_rel:5.2f}m r={roll_deg:+5.1f}deg p={pitch_deg:+5.1f}deg"
                in_final = bool(cmd.ever_exited_tunnel[0].item()) and skill_val == SKILL_LOCO and not blend_val
                composed = composite_parkour_hud(
                  raw,
                  top_text=top_line,
                  bottom_text=bot_line,
                  foot_contacts=_extract_foot_contacts(env),
                  mode_badge=badge,
                  mode_code=mode_code,
                  failed=(upper_val > 1.0) if in_final else False,
                  font=hud_font,
                )
                writer.append_data(composed)
                frames_written += 1
                seg_frames += 1

            obs, _, terminated, truncated, _ = env.step(action)
            if bool((terminated | truncated)[0].item()):
              ended_reason = "terminated" if bool(terminated[0].item()) else "truncated"
              break

        eval_trace = {k: np.asarray(v) for k, v in trace.items()}
        eval_trace["course"] = spec.name
        eval_trace["init_roll_deg"] = float(spec.init_roll_deg)
        eval_trace["origin_y_m"] = origin_y
        eval_trace["corridor_half_y_m"] = corridor_hy
        eval_trace["plat_x_m"] = plat_x
        eval_trace["plat_z_m"] = plat_z
        eval_trace["drop_x_m"] = drop_x
        eval_trace["lower_z_m"] = lower_z
        eval_trace["gap_end_x_m"] = gap_end_x
        eval_trace["tunnel_end_x_m"] = tun_end_x
        eval_trace["step_dt"] = step_dt
        verdict = evaluate_stage2a_gauntlet_trace(eval_trace, accept_cfg)
        verdicts.append(verdict)
        segment_reports.append(
          {
            "col_idx": col_idx,
            "course": spec.name,
            "steps_recorded": len(trace["skill_id"]),
            "frames_written": seg_frames,
            "ended_reason": ended_reason,
            "max_x_rel_m": round(float(np.max(eval_trace["root_x_m"]) - origin_x), 3),
            "transitions": transitions,
            **verdict,
          }
        )
    finally:
      if writer is not None:
        writer.close()

    if preflight:
      dummy = np.full((height, width, 3), 96, dtype=np.uint8)
      hud_check = composite_parkour_hud(
        dummy,
        top_text=f"{run_label} | EASY | preflight",
        bottom_text="x=0.00m r=+0.0deg p=+0.0deg",
        foot_contacts=[True, True, True, True],
        mode_badge=f"ACTIVE: {SKILL_NAMES[SKILL_LOCO]}",
        mode_code=2,
        failed=False,
        font=hud_font,
      )
      card_check = render_title_card(
        width,
        height,
        title=f"{run_label} | preflight",
        subtitle="Stage II-A HUD/title preflight",
        font=card_font,
      )
      if hud_check.shape != (height, width, 3) or card_check.shape != (height, width, 3):
        raise RuntimeError("Preflight HUD/title card shape mismatch")

    if tmp_mp4 is not None and output_mp4 is not None:
      tmp_mp4.replace(output_mp4)

    summary = summarize_stage2a_gauntlet_trials(verdicts, accept_cfg)
    if is_unified:
      assert u_meta is not None
      return {
        "protocol": "stage2b_unified_gauntlet_video_v1",
        "preflight": bool(preflight),
        "label": run_label,
        "device": device,
        "courses": list(course_names),
        "unified_checkpoint": u_meta["path"],
        "unified_checkpoint_sha256": u_meta["sha256"],
        "telemetry_ema_alpha": telemetry_ema_alpha,
        "output_mp4": str(output_mp4) if output_mp4 is not None else None,
        "frames_written": frames_written,
        "raycast_checks": ray_checks,
        "segments": segment_reports,
        "summary": summary,
      }
    assert metas is not None
    return {
      "protocol": "stage2a_gauntlet_video_v1",
      "preflight": bool(preflight),
      "label": run_label,
      "device": device,
      "courses": list(course_names),
      "skill_checkpoints": {str(sid): metas[sid]["path"] for sid in range(NUM_SKILLS)},
      "output_mp4": str(output_mp4) if output_mp4 is not None else None,
      "frames_written": frames_written,
      "raycast_checks": ray_checks,
      "segments": segment_reports,
      "summary": summary,
    }
  except Exception:
    if tmp_mp4 is not None:
      tmp_mp4.unlink(missing_ok=True)
    raise
  finally:
    env.close()


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--unified-checkpoint", type=Path, default=None)
  parser.add_argument("--skill0-checkpoint", type=Path, default=None)
  parser.add_argument("--skill1-checkpoint", type=Path, default=None)
  parser.add_argument("--skill2-checkpoint", type=Path, default=None)
  parser.add_argument("--skill3-checkpoint", type=Path, default=None)
  parser.add_argument("--skill4-checkpoint", type=Path, default=None)
  parser.add_argument("--skill5-checkpoint", type=Path, default=None)
  parser.add_argument("--courses", nargs="+", default=["easy", "hard"])
  parser.add_argument("--output-mp4", type=Path, default=None)
  parser.add_argument("--output-json", type=Path, default=None)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
  parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
  parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
  parser.add_argument("--distance", type=float, default=2.65)
  parser.add_argument("--elevation", type=float, default=-16.0)
  parser.add_argument("--azimuth", type=float, default=115.0)
  parser.add_argument("--max-seconds", type=float, default=None)
  parser.add_argument("--label", default=None)
  parser.add_argument("--preflight", action="store_true")
  args = parser.parse_args(argv)

  if not args.preflight and args.output_mp4 is None:
    parser.error("--output-mp4 is required unless --preflight is set")

  if args.unified_checkpoint is not None:
    ckpts: tuple[Path, ...] | None = None
  else:
    raw_ckpts = (
      args.skill0_checkpoint,
      args.skill1_checkpoint,
      args.skill2_checkpoint,
      args.skill3_checkpoint,
      args.skill4_checkpoint,
      args.skill5_checkpoint,
    )
    if any(c is None for c in raw_ckpts):
      parser.error("Provide --unified-checkpoint or all 6 --skill0..5-checkpoint arguments")
    ckpts = tuple(c for c in raw_ckpts if c is not None)

  report = record_gauntlet_video(
    skill_checkpoints=ckpts,
    unified_checkpoint=args.unified_checkpoint,
    courses=args.courses,
    output_mp4=args.output_mp4,
    device=args.device,
    seed=args.seed,
    width=args.width,
    height=args.height,
    fps=args.fps,
    distance=args.distance,
    elevation=args.elevation,
    azimuth=args.azimuth,
    max_seconds=args.max_seconds,
    label=args.label,
    preflight=args.preflight,
  )

  out_json = args.output_json
  if out_json is None and args.output_mp4 is not None and not args.preflight:
    out_json = args.output_mp4.with_suffix(".summary.json")
  if out_json is not None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

  if args.preflight:
    print(json.dumps(report["raycast_checks"]))
    print("GAUNTLET_VIDEO_PREFLIGHT_OK")
    return 0

  print(json.dumps({"output_mp4": report["output_mp4"], "frames_written": report["frames_written"], "summary": report["summary"]}, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
