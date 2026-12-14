"""Unitree Go2 constants."""

from dataclasses import replace
from pathlib import Path

import mujoco

from src import SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg, DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import ElectricActuator, reflected_inertia
# from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

GO2_XML: Path = (
  SRC_PATH / "assets" / "robots" / "unitree_go2" / "xmls" / "go2.xml"
)
assert GO2_XML.exists()


# def get_assets(meshdir: str) -> dict[str, bytes]:
#   assets: dict[str, bytes] = {}
#   update_assets(assets, GO2_XML.parent / "assets", meshdir)
#   return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(GO2_XML))
  # spec.assets = get_assets(spec.meshdir)
  return spec


##
# Actuator config.
##

GO2_ACTUATOR_HIP = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*hip_.*",
  ),
  stiffness=20.0,
  damping=1.0,
  effort_limit=23.5,
  armature=0.01,
)
GO2_ACTUATOR_THIGH = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*thigh_.*",
  ),
  stiffness=20.0,
  damping=1.0,
  effort_limit=23.5,
  armature=0.01,
)
GO2_ACTUATOR_CALF = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*calf_.*",
  ),
  stiffness=40.0,
  damping=2.0,
  effort_limit=45,
  armature=0.02,
)

GO2_JOINT_VELOCITY_LIMITS: tuple[float, ...] = (30.1, 30.1, 15.7) * 4
GO2_JOINT_EFFORT_LIMITS: tuple[float, ...] = (23.5, 23.5, 45.0) * 4


def make_go2_dc_motor_actuators(sat_mult: float = 1.5) -> tuple[DcMotorActuatorCfg, ...]:
  """Build Unitree Go2 DC-motor actuators with hardware speed-torque envelopes."""
  if sat_mult < 1.0:
    raise ValueError(f"sat_mult must be >= 1.0, got {sat_mult}")
  m = float(sat_mult)
  return (
    DcMotorActuatorCfg(
      target_names_expr=(".*hip_.*",),
      stiffness=20.0,
      damping=1.0,
      effort_limit=23.5,
      saturation_effort=23.5 * m,
      velocity_limit=30.1,
      armature=0.01,
    ),
    DcMotorActuatorCfg(
      target_names_expr=(".*thigh_.*",),
      stiffness=20.0,
      damping=1.0,
      effort_limit=23.5,
      saturation_effort=23.5 * m,
      velocity_limit=30.1,
      armature=0.01,
    ),
    DcMotorActuatorCfg(
      target_names_expr=(".*calf_.*",),
      stiffness=40.0,
      damping=2.0,
      effort_limit=45.0,
      saturation_effort=45.0 * m,
      velocity_limit=15.7,
      armature=0.02,
    ),
  )


def make_go2_sysid_dc_motor_actuators(
  sat_scale: float = 1.0,
  calf_velocity_limit: float = 24.5,
) -> tuple[DcMotorActuatorCfg, ...]:
  """Build Unitree Go2 DC-motor actuators calibrated from 2026-12-01 hardware logs."""
  if sat_scale < 0.8:
    raise ValueError(f"sat_scale must be >= 0.8, got {sat_scale}")
  if calf_velocity_limit <= 0.0:
    raise ValueError(f"calf_velocity_limit must be > 0.0, got {calf_velocity_limit}")
  s = float(sat_scale)
  return (
    DcMotorActuatorCfg(
      target_names_expr=(".*hip_.*",),
      stiffness=20.0,
      damping=1.0,
      effort_limit=23.5,
      saturation_effort=max(23.5 * 1.15 * s, 23.5),
      velocity_limit=30.1,
      armature=0.01,
    ),
    DcMotorActuatorCfg(
      target_names_expr=(".*thigh_.*",),
      stiffness=20.0,
      damping=1.0,
      effort_limit=28.0,
      saturation_effort=max(23.5 * 1.25 * s, 28.0),
      velocity_limit=30.1,
      armature=0.01,
    ),
    DcMotorActuatorCfg(
      target_names_expr=(".*calf_.*",),
      stiffness=40.0,
      damping=2.0,
      effort_limit=49.5,
      saturation_effort=max(45.0 * 1.15 * s, 49.5),
      velocity_limit=float(calf_velocity_limit),
      armature=0.02,
    ),
  )

##
# Keyframes.
##


INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.32),
  joint_pos={
    ".*thigh_joint": 0.9,
    ".*calf_joint": -1.8,
    ".*R_hip_joint": 0.1,
    ".*L_hip_joint": -0.1,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

_foot_regex = "^[FR][LR]_foot_collision$"

# This disables all collisions except the feet.
# Furthermore, feet self collisions are disabled.
FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(_foot_regex,),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
  solimp=(0.9, 0.95, 0.023),
)

# This enables all collisions, excluding self collisions.
# Foot collisions are given custom condim, friction and solimp.
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={_foot_regex: 3, ".*_collision": 1},
  priority={_foot_regex: 1,
            ".*_collision": 1},
  friction={_foot_regex: (0.6,)},
  solimp={_foot_regex: (0.9, 0.95, 0.023)},
  contype=1,
  conaffinity=0,
)

# Bit 0 keeps the existing robot/terrain contact policy. Each leg gets its
# own additional bit and accepts only the other three legs. This enables all
# inter-leg geometry pairs without also enabling leg/trunk or same-leg contacts.
_leg_collision_bits = {
  leg: 1 << (index + 1) for index, leg in enumerate(("FR", "FL", "RR", "RL"))
}
_all_leg_collision_bits = sum(_leg_collision_bits.values())
LEG_SELF_COLLISION = replace(
  FULL_COLLISION,
  contype={
    **{f"{leg}_.*_collision": 1 | bit for leg, bit in _leg_collision_bits.items()},
    ".*_collision": 1,
  },
  conaffinity={
    **{
      f"{leg}_.*_collision": _all_leg_collision_bits ^ bit
      for leg, bit in _leg_collision_bits.items()
    },
    ".*_collision": 0,
  },
)

##
# Final config.
##

GO2_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    GO2_ACTUATOR_HIP,
    GO2_ACTUATOR_THIGH,
    GO2_ACTUATOR_CALF,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_go2_robot_cfg() -> EntityCfg:
  """Get a fresh Go2 robot configuration instance.

  Returns a new EntityCfg instance each time to avoid mutation issues when
  the config is shared across multiple places.
  """
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=GO2_ARTICULATION,
  )

if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_go2_robot_cfg())

  viewer.launch(robot.spec.compile())
