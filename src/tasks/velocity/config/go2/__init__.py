from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  HIMloco_Go2_env_cfg,
  HIMloco_Go2_LPACRL_env_cfg,
  unitree_go2_flat_env_cfg,
  unitree_go2_rough_env_cfg,
)
from .rl_cfg import unitree_go2_him_runner_cfg

register_mjlab_task(
  task_id="Unitree-Go2-HIM",
  env_cfg=HIMloco_Go2_env_cfg(),
  play_env_cfg=HIMloco_Go2_env_cfg(play=True),
  rl_cfg=unitree_go2_him_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Separate task/config: pure HIM does not inherit the new sampler or history.
_lp_rl_cfg = unitree_go2_him_runner_cfg()
_lp_rl_cfg.run_name = "Go2-HIM-LP-ACRL"
register_mjlab_task(
  task_id="Unitree-Go2-HIM-LP-ACRL",
  env_cfg=HIMloco_Go2_LPACRL_env_cfg(),
  play_env_cfg=HIMloco_Go2_LPACRL_env_cfg(play=True),
  rl_cfg=_lp_rl_cfg,
  runner_cls=VelocityOnPolicyRunner,
)
