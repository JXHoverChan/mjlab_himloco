"""Blind pure-proprioceptive Stage 3A parkour task registrations."""

from __future__ import annotations

from mjlab.tasks.registry import register_mjlab_task

from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_go2_blind_command_jump_env_cfg,
  unitree_go2_blind_crawl_env_cfg,
  unitree_go2_blind_drop_recovery_env_cfg,
  unitree_go2_blind_fall_recovery_env_cfg,
  unitree_go2_blind_parkour_gauntlet_env_cfg,
  unitree_go2_blind_platform_climb_env_cfg,
)
from .rl_cfg import (
  unitree_go2_blind_command_jump_runner_cfg,
  unitree_go2_blind_crawl_runner_cfg,
  unitree_go2_blind_drop_recovery_runner_cfg,
  unitree_go2_blind_fall_recovery_runner_cfg,
  unitree_go2_blind_parkour_gauntlet_runner_cfg,
  unitree_go2_blind_platform_climb_runner_cfg,
)

register_mjlab_task(
  task_id="Unitree-Go2-Blind-Platform-Climb",
  env_cfg=unitree_go2_blind_platform_climb_env_cfg(play=False),
  play_env_cfg=unitree_go2_blind_platform_climb_env_cfg(play=True),
  rl_cfg=unitree_go2_blind_platform_climb_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Blind-Drop-Recovery",
  env_cfg=unitree_go2_blind_drop_recovery_env_cfg(play=False),
  play_env_cfg=unitree_go2_blind_drop_recovery_env_cfg(play=True),
  rl_cfg=unitree_go2_blind_drop_recovery_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Blind-Command-Jump",
  env_cfg=unitree_go2_blind_command_jump_env_cfg(play=False),
  play_env_cfg=unitree_go2_blind_command_jump_env_cfg(play=True),
  rl_cfg=unitree_go2_blind_command_jump_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Blind-Crawl",
  env_cfg=unitree_go2_blind_crawl_env_cfg(play=False),
  play_env_cfg=unitree_go2_blind_crawl_env_cfg(play=True),
  rl_cfg=unitree_go2_blind_crawl_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Blind-Fall-Recovery",
  env_cfg=unitree_go2_blind_fall_recovery_env_cfg(play=False),
  play_env_cfg=unitree_go2_blind_fall_recovery_env_cfg(play=True),
  rl_cfg=unitree_go2_blind_fall_recovery_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Blind-Parkour-Gauntlet",
  env_cfg=unitree_go2_blind_parkour_gauntlet_env_cfg(play=False),
  play_env_cfg=unitree_go2_blind_parkour_gauntlet_env_cfg(play=True),
  rl_cfg=unitree_go2_blind_parkour_gauntlet_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
