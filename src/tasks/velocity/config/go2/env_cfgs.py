"""Unitree Go2 velocity environment configurations."""

import math
from dataclasses import dataclass, field, fields
from copy import deepcopy
from typing import Literal

from src.assets.robots import (
  get_go2_robot_cfg,
)
from src.assets.robots.unitree_go2.go2_constants import LEG_SELF_COLLISION
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.managers.observation_manager import ObservationTermCfg, ObservationGroupCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from src.tasks.velocity.mdp.lp_acrl import LpAcrlConfig, TERRAIN_NAMES, terrain_names, maximum_planar_command_speed, command_box
from src.tasks.velocity.mdp.lp_acrl_terms import (
  LpAcrlCurriculum, LpPreparedStartVelocityCommandCfg, LpTaskVelocityCommandCfg, lp_episode_return,
  out_of_task_patch, record_lp_acrl_step,
)
from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from src.tasks.velocity import mdp as local_mdp
from src.tasks.velocity.mdp.reward_profiles import RewardProfile, apply_him_reward_profile
from src.tasks.velocity.mdp.stratified_velocity_command import StratifiedVelocityCommandCfg

TerrainType = Literal["rough", "obstacles"]


def unitree_go2_rough_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree Go2 rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 200
  cfg.sim.contact_sensor_maxmatch = 256
  cfg.sim.nconmax = None

  cfg.scene.entities = {"robot": get_go2_robot_cfg()}

  # Set raycast sensor frame to Go2 base_link.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "base_link"

  foot_names = ("FR", "FL", "RR", "RL")
  site_names = ("FR", "FL", "RR", "RL")
  geom_names = tuple(f"{name}_foot_collision" for name in foot_names)

  foot_height_scan = TerrainHeightSensorCfg(
    name="foot_height_scan",
    frame=tuple(
      ObjRef(type="site", name=site_name, entity="robot")
      for site_name in site_names
    ),
    ray_alignment="yaw",
    pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=4),
    max_distance=1.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (foot_height_scan,)
  cfg.observations["critic"].terms["foot_height"].func = local_mdp.foot_height
  cfg.observations["critic"].terms["foot_height"].params = {
    "sensor_name": foot_height_scan.name,
  }

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=geom_names, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  nonfoot_ground_cfg = ContactSensorCfg(
    name="nonfoot_ground_touch",
    primary=ContactMatch(
      mode="geom",
      entity="robot",
      # Grab all collision geoms...
      pattern=r".*_collision\d*$",
      # Except for the foot geoms.
      exclude=tuple(geom_names),
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )

  thigh_geom_names = tuple(
    f"{leg}_thigh_collision" for leg in foot_names
  )
  thigh_ground_cfg = ContactSensorCfg(
    name="thigh_ground_touch",
    primary=ContactMatch(
      mode="geom",
      entity="robot",
      pattern=thigh_geom_names,
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )

  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    nonfoot_ground_cfg,
    thigh_ground_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)

  cfg.viewer.body_name = "base_link"
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)

  cfg.rewards["pose"].params["std_standing"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.05,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.1,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.15,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.15,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.35,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.5,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.15,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.35,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.5,
  }

  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names

  # cfg.rewards["foot_gait"].params["offset"] = [0.0, 0.5, 0.5, 0.0]
  cfg.rewards.pop("foot_gait", None)

  cfg.terminations.pop("fell_over", None)

  cfg.terminations["illegal_contact_1"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": thigh_ground_cfg.name},
  )

  cfg.terminations["nonfoot_ground_2"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": nonfoot_ground_cfg.name, "force_threshold": 10.0},
  )

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_go2_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree Go2 flat terrain velocity configuration."""
  cfg = unitree_go2_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Remove raycast sensor and height scan (no terrain to scan).
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  # Disable terrain curriculum (not present in play mode since rough clears all).
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  return cfg

def HIMloco_Go2_env_cfg(
  play: bool = False,
  reward_profile: RewardProfile = "baseline_v2",
) -> ManagerBasedRlEnvCfg:
  """Current Go2 HIM task; experiment versions live in run metadata, not factories.

  2026-10-19 (2.3): retain the recorded 2.2 task/rewards/curricula and train
  from scratch, using the 45D next-state target/root velocity of 3.1.
  2026-10-21 (2.4): inter-leg contact termination, 0--25 cm stairs, 40 deg slopes.
  Historical task configurations remain in each training run's params/env.yaml.
  """
  cfg = unitree_go2_rough_env_cfg(play=play)

  # 2026-10-21: different legs now collide physically in training and play.
  # Keep the base asset/frozen benchmark policy unchanged; it explicitly omits
  # self-collisions. Same-leg and leg/trunk contacts remain filtered here.
  cfg.scene.entities["robot"].collisions = (LEG_SELF_COLLISION,)

  # 2026-10-21 (2.4): move physical terrain ranges toward HIM Appendix A.3.
  # User-selected stairs: 0--25 cm, retaining an easy level 0 and raising the
  # upper range beyond historical 2.3's 10 cm (paper stair range is 5--23 cm).
  # Slopes: reduce 45 to 40 degrees. mjlab interpolates rise/run, not angle,
  # so only the slope endpoints (not each intermediate level) match the paper.
  # Copy the nested preset so changing this task cannot mutate other tasks.
  assert cfg.scene.terrain is not None
  assert cfg.scene.terrain.terrain_generator is not None
  terrain_generator = deepcopy(cfg.scene.terrain.terrain_generator)
  for name in ("pyramid_stairs", "pyramid_stairs_inv"):
    terrain_generator.sub_terrains[name].step_height_range = (0.0, 0.25)
  for name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
    terrain_generator.sub_terrains[name].slope_range = (
      0.0, math.tan(math.radians(40.0)),
    )
  cfg.scene.terrain.terrain_generator = terrain_generator

  cfg.terminations["terrain_bounds"] = TerminationTermCfg(
    func=local_mdp.out_of_terrain_bounds,
    params={"margin": 0.3},
    time_out=True,
  )


  if not play:
    # Sampling runs at every command timer expiry, not just episode reset.
    cfg.commands["twist"] = StratifiedVelocityCommandCfg(
      **vars(cfg.commands["twist"]), record_task_metrics_before_reset=False,
    )
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=local_mdp.AdaptiveTerrainCurriculum,
      params={
        "command_name": "twist",
        "command_activity_threshold": 0.1,
        "terrain_down_distance_ratio": 0.5,
        "linear_error_up_threshold": 0.75,
        "linear_error_down_threshold": 1.10,
        "yaw_error_up_threshold": 0.20,
        "yaw_error_down_threshold": 0.35,
      },
    )
    cfg.curriculum["command_vel"] = CurriculumTermCfg(
      func=local_mdp.StratifiedVelocityCurriculum,
      params={
        "command_name": "twist",
        "mode_probabilities": {
          "standing": 0.05,
          "low_forward": 0.15,
          "low_backward": 0.15,
          "lateral": 0.10,
          "pure_yaw": 0.20,
          "translation": 0.10,
          "combined": 0.25,
        },
        "linear_speed_band": (0.2, 0.8),
        "yaw_speed_band": (0.05, 1.0),
        "initial_ranges": {
          "lin_vel_x": (-0.5, 1.0),
          "lin_vel_y": (-0.5, 0.5),
          "ang_vel_z": (-0.5, 0.5),
        },
        "maximum_ranges": {
          "lin_vel_x": (-1.5, 2.5),
          "lin_vel_y": (-1.5, 1.5),
          "ang_vel_z": (-1.5, 1.5),
        },
        "error_up_threshold": 0.7,
        "error_down_threshold": 1.0,
        "level_step": 0.025,
        "update_every_episodes": 4096,
      },
    )
  # mjlab clamps 10 to row 9: initialize uniformly over training levels 0..9,
  # exactly as recorded for 2.2. Do not introduce a new easy-start curriculum.
  cfg.scene.terrain.max_init_terrain_level = 10
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (-1.5, 2.5)
  twist_cmd.ranges.lin_vel_y = (-1.5, 1.5)
  twist_cmd.ranges.ang_vel_z = (-1.5, 1.5)

  # The critic needs clearance above the local terrain under each foot.  The
  # Go2 rough configuration wires this term to the per-foot terrain sensor;
  # keeping it sensor-based avoids exposing absolute map elevation.
  cfg.rewards.pop("foot_clearance", None)
  cfg.rewards["terrain_progress"] = RewardTermCfg(
    func=local_mdp.terrain_progress,
    weight=0.1,
    params={
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )
  # cfg.rewards["foot_terrain_clearance"] = RewardTermCfg(
  #   func=local_mdp.feet_terrain_clearance,
  #   weight=-1.0,
  #   params={
  #     "target_height": 0.15,
  #     "height_sensor_name": foot_height_scan.name,
  #     "command_name": "twist",
  #     "command_threshold": 0.1,
  #     "asset_cfg": SceneEntityCfg("robot", site_names=site_names),
  #   },
  # )

  # Allow incidental calf/hip/body terrain contacts in HIM locomotion.
  # Keep illegal_contact_1, which monitors thigh/terrain contact.
  cfg.terminations.pop("nonfoot_ground_2", None)

  # Only robot/robot contacts reach this sensor; terrain is outside base_link's
  # subtree. The collision masks above restrict these to different legs.
  # Keep every physics substep in the control interval so brief contacts count.
  leg_self_contact = ContactSensorCfg(
    name="leg_self_contact",
    primary=ContactMatch(
      mode="geom", pattern=r"^[FR][LR]_.*_collision$", entity="robot",
    ),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    secondary_policy="error",
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
    history_length=cfg.decimation,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (leg_self_contact,)
  cfg.terminations["leg_self_collision"] = TerminationTermCfg(
    func=local_mdp.illegal_contact,
    params={"sensor_name": leg_self_contact.name, "force_threshold": 0.0},
  )

  # HIM receives proprioception history; terrain height remains privileged to the critic.
  for group in ("actor", "critic"):
    cfg.observations[group].terms["phase"].func = local_mdp.phase_for_commanded_motion
  cfg.observations["actor"].terms.pop("height_scan")
  cfg.observations["actor"].history_length = 6
  cfg.observations["actor"].flatten_history_dim = False

  # HIM's target describes the next physical state, without commands or phase.
  # Its 42 proprioceptive values plus true body-frame linear velocity form a
  # clean 45D teacher input; the source retains its 47D actor history.
  target_enc_terms = {
    name: deepcopy(cfg.observations["actor"].terms[name])
    for name in (
      "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions",
    )
  }
  for term in target_enc_terms.values():
    term.noise = None
  velocity_term = ObservationTermCfg(func=envs_mdp.base_lin_vel)
  target_enc_terms["base_lin_vel"] = deepcopy(velocity_term)
  cfg.observations["target_encoder"] = ObservationGroupCfg(
    terms=target_enc_terms,
    concatenate_terms=True,
    enable_corruption=False,
    history_length=0,
  )

  # Supervise the source head with the same root-link velocity as the target,
  # rather than the velocity of the offset IMU site.
  cfg.observations["velocity"] = ObservationGroupCfg(
    terms={"base_lin_vel": velocity_term},
    concatenate_terms=True,
    enable_corruption=False,
    history_length=0,
  )

  apply_him_reward_profile(cfg, reward_profile)

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

  return cfg


# Independent experiment family. The pure HIM factory above intentionally has
# no LP-ACRL flags, task sampler, score accumulator, or changed history length.


@dataclass(kw_only=True)
class HIMLpAcrlGo2EnvCfg(ManagerBasedRlEnvCfg):
  """HIM + joint-task LP-ACRL; never modifies the pure HIM configuration.

  lp_acrl is authoritative for the joint-task map and the score source. Tyro
  reconstructs this dataclass after nested overrides; __post_init__ wires the
  resulting settings into the managers, not stale factory-time copies.
  """
  lp_acrl: LpAcrlConfig = field(default_factory=lambda: LpAcrlConfig(terrain_representation="bank"))
  terminate_body_ground_contact: bool = False
  terminate_hip_ground_contact: bool = False
  command_preparation_seconds: tuple[float, float] = (0., 0.)
  terrain_ray_bvh_leaf_size: int = 2
  actor_history_length: int = 5
  foot_friction_range: tuple[float, float] = (0.3, 1.6)
  push_interval_s: tuple[float, float] = (5.0, 6.0)
  push_planar_only: bool = False
  base_inertia_alpha_range: tuple[float, float] = (0.0, 0.0)
  reset_joint_pos_range: tuple[float, float] = (0.0, 0.0)
  enable_aux_terrain_state: bool = False

  def __post_init__(self):
    if type(self.terrain_ray_bvh_leaf_size) is not int or self.terrain_ray_bvh_leaf_size < 1:
      raise ValueError("Terrain ray BVH leaf size must be a positive integer")
    if type(self.actor_history_length) is not int or self.actor_history_length < 1:
      raise ValueError("Actor history length must be a positive integer")
    if (len(self.foot_friction_range) != 2
        or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
               for x in self.foot_friction_range)
        or not 0.0 < self.foot_friction_range[0] <= self.foot_friction_range[1]):
      raise ValueError("Foot friction range must be ordered positive finite bounds")
    if (len(self.push_interval_s) != 2
        or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
               for x in self.push_interval_s)
        or not 0.0 < self.push_interval_s[0] <= self.push_interval_s[1]):
      raise ValueError("Push interval range must be ordered positive finite bounds")
    if not isinstance(self.push_planar_only, bool):
      raise ValueError("push_planar_only must be a boolean")
    if not isinstance(self.terminate_hip_ground_contact, bool):
      raise ValueError("terminate_hip_ground_contact must be a boolean")
    if (len(self.base_inertia_alpha_range) != 2
        or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
               for x in self.base_inertia_alpha_range)
        or not (-0.5 <= self.base_inertia_alpha_range[0] <= self.base_inertia_alpha_range[1] <= 0.5)):
      raise ValueError("base_inertia_alpha_range must be ordered finite bounds within [-0.5, 0.5]")
    if (len(self.reset_joint_pos_range) != 2
        or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
               for x in self.reset_joint_pos_range)
        or not self.reset_joint_pos_range[0] <= self.reset_joint_pos_range[1]):
      raise ValueError("reset_joint_pos_range must be ordered finite bounds")
    if (
      self.lp_acrl.initial_state_profile == "terrain_poses_v1"
      and (float(self.reset_joint_pos_range[0]) != 0.0 or float(self.reset_joint_pos_range[1]) != 0.0)
    ):
      raise ValueError(
        "reset_joint_pos_range must be (0.0, 0.0) when lp_acrl.initial_state_profile == 'terrain_poses_v1'"
      )
    if not isinstance(self.enable_aux_terrain_state, bool):
      raise ValueError("enable_aux_terrain_state must be a boolean")
    if not self.commands:
      raise ValueError("HIM LP-ACRL configuration requires the shared robot/MDP terms")
    from src.terrain_bank import BankTerrainCfg, validate_task_terrain_storage
    # Reconstructed CLI configs must not mutate their parent/shared terrain.
    self.scene = deepcopy(self.scene)
    generator = self.scene.terrain.terrain_generator
    names = terrain_names(self.lp_acrl)
    if set(generator.sub_terrains) not in (set(TERRAIN_NAMES), set(names)):
      raise ValueError("HIM LP-ACRL source set differs from its explicit terrain profile")
    sources = {name: deepcopy(sub.source if isinstance(sub, BankTerrainCfg) else sub)
               for name, sub in generator.sub_terrains.items()}
    if self.lp_acrl.terrain_profile == "complete_v1":
      from src.training_terrains import complete_training_sources
      # Source size precedes native obstacle-density authoring, including CLI reconstruction.
      for sub in sources.values():
        sub.size = (self.lp_acrl.patch_size, self.lp_acrl.patch_size)
      sources = complete_training_sources(sources, names)
    generator.num_cols = len(names)
    generator.sub_terrains = sources
    generator.curriculum = True
    generator.num_rows = self.lp_acrl.levels
    self.events = self.events.copy()
    self.events.pop("task_terrain_storage", None)
    if self.lp_acrl.terrain_representation == "bank":
      generator.num_rows = 1
      generator.sub_terrains = {name: BankTerrainCfg(
          source=sub, levels=self.lp_acrl.levels, key=name,
          proportion=sub.proportion, difficulty_range=generator.difficulty_range,
          color_scheme=generator.color_scheme) for name, sub in sources.items()}
      self.events["task_terrain_storage"] = EventTermCfg(
          func=validate_task_terrain_storage, mode="startup")
    generator.size = (self.lp_acrl.patch_size, self.lp_acrl.patch_size)
    self.scene.terrain.max_init_terrain_level = 0
    # Keep the inherited 20 s default, but honor explicit diagnostic horizons.
    # Duration is part of the task contract, not an automatic map-size fix.
    self.observations["actor"].history_length = self.actor_history_length
    if "foot_friction" in self.events:
      self.events["foot_friction"] = deepcopy(self.events["foot_friction"])
      self.events["foot_friction"].params["ranges"] = (
        float(self.foot_friction_range[0]),
        float(self.foot_friction_range[1]),
      )
    if "push_robot" in self.events:
      self.events["push_robot"] = deepcopy(self.events["push_robot"])
      self.events["push_robot"].interval_range_s = (
        float(self.push_interval_s[0]),
        float(self.push_interval_s[1]),
      )
      if self.push_planar_only:
        vr = self.events["push_robot"].params["velocity_range"]
        self.events["push_robot"].params["velocity_range"] = {
          "x": vr["x"],
          "y": vr["y"],
        }
    self.events.pop("randomize_terrain", None)
    if "reset_robot_joints" in self.events:
      self.events["reset_robot_joints"] = deepcopy(self.events["reset_robot_joints"])
      self.events["reset_robot_joints"].params["position_range"] = (
        float(self.reset_joint_pos_range[0]),
        float(self.reset_joint_pos_range[1]),
      )
    self.events.pop("base_pseudo_inertia", None)
    if (
      float(self.base_inertia_alpha_range[0]) != 0.0
      or float(self.base_inertia_alpha_range[1]) != 0.0
    ):
      pseudo_event = EventTermCfg(
        mode="startup",
        func=envs_mdp.dr.pseudo_inertia,
        params={
          "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
          "alpha_range": (
            float(self.base_inertia_alpha_range[0]),
            float(self.base_inertia_alpha_range[1]),
          ),
        },
      )
      # Run base_pseudo_inertia BEFORE base_com so base_com's body_ipos offset is not overwritten.
      reordered_events: dict[str, EventTermCfg] = {}
      inserted_pseudo = False
      for event_name, event_cfg in self.events.items():
        if event_name == "base_com":
          reordered_events["base_pseudo_inertia"] = pseudo_event
          inserted_pseudo = True
        reordered_events[event_name] = event_cfg
      if not inserted_pseudo:
        reordered_events["base_pseudo_inertia"] = pseudo_event
      self.events = reordered_events
    command = self.commands["twist"]
    from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommandCfg as BaseCommandCfg
    params = {f.name: getattr(command, f.name) for f in fields(BaseCommandCfg)}
    params.update(resampling_time_range=(20.0, 20.0), heading_command=False,
                  rel_heading_envs=0., rel_standing_envs=0., rel_world_envs=0.,
                  rel_forward_envs=0., init_velocity_prob=0.)
    params["ranges"] = deepcopy(command.ranges)
    params["ranges"].heading = None
    if self.lp_acrl.command_profile != "legacy":
      lower, upper = command_box(self.lp_acrl)
      params["ranges"].lin_vel_x = (lower[0], upper[0])
      params["ranges"].lin_vel_y = (lower[1], upper[1])
      params["ranges"].ang_vel_z = (lower[2], upper[2])
    if self.command_preparation_seconds == (0., 0.):
      self.commands["twist"] = LpTaskVelocityCommandCfg(**params)
    else:
      self.commands["twist"] = LpPreparedStartVelocityCommandCfg(
        **params, preparation_seconds=self.command_preparation_seconds,
      )
    self.curriculum = {"lp_acrl": CurriculumTermCfg(func=LpAcrlCurriculum)}
    self.metrics = {**self.metrics,
                    "epte_sp": MetricsTermCfg(func=record_lp_acrl_step, reduce="last"),
                    "lp_episode_return": MetricsTermCfg(func=lp_episode_return, reduce="last")}
    if self.lp_acrl.initial_state_profile == "terrain_poses_v1":
      from src.tasks.velocity.mdp.lp_acrl_terms import reset_root_from_terrain_poses
      self.events = deepcopy(self.events)
      self.events["reset_base"].func = reset_root_from_terrain_poses
      extent = self.lp_acrl.initial_state_xy_extent
      self.events["reset_base"].params["pose_range"].update(x=(-extent, extent), y=(-extent, extent))
    self.terminations = self.terminations.copy()
    self.terminations.pop("terrain_bounds", None)
    self.terminations["task_patch_bounds"] = TerminationTermCfg(func=out_of_task_patch)

    # Reconstruct this optional training-only term from its flag, including
    # on a dataclass/CLI override of a configuration that already contains it.
    self.scene.sensors = tuple(
      s for s in self.scene.sensors or () if s.name != "body_ground_touch"
    )
    self.terminations.pop("body_ground_contact", None)
    if self.terminate_body_ground_contact:
      body_ground = ContactSensorCfg(
        name="body_ground_touch",
        primary=ContactMatch(mode="geom", entity="robot", pattern=(
          "base1_collision", "base2_collision", "base3_collision",
        )),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        secondary_policy="error",
        fields=("force",),
        reduce="maxforce",
        num_slots=1,
        history_length=self.decimation,
      )
      self.scene.sensors += (body_ground,)
      # Any force-bearing torso/terrain contact in this control interval is
      # a physical failure, not a timeout. No contact is exposed to the actor.
      self.terminations["body_ground_contact"] = TerminationTermCfg(
        func=local_mdp.illegal_contact,
        params={"sensor_name": body_ground.name, "force_threshold": 0.0},
      )

    self.scene.sensors = tuple(
      s for s in self.scene.sensors or () if s.name != "hip_ground_touch"
    )
    self.terminations.pop("hip_ground_contact", None)
    if self.terminate_hip_ground_contact:
      hip_ground = ContactSensorCfg(
        name="hip_ground_touch",
        primary=ContactMatch(mode="geom", entity="robot", pattern=(
          "FR_hip_collision", "FL_hip_collision", "RR_hip_collision", "RL_hip_collision",
        )),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        secondary_policy="error",
        fields=("force",),
        reduce="maxforce",
        num_slots=1,
        history_length=self.decimation,
      )
      self.scene.sensors += (hip_ground,)
      self.terminations["hip_ground_contact"] = TerminationTermCfg(
        func=local_mdp.illegal_contact,
        params={"sensor_name": hip_ground.name, "force_threshold": 1.0},
      )

    if self.enable_aux_terrain_state:
      sensor_names = {s.name for s in (self.scene.sensors or ())}
      extra_sensors = []
      if "him_base_height_scan" not in sensor_names:
        extra_sensors.append(
          RayCastSensorCfg(
            name="him_base_height_scan",
            frame=ObjRef(type="body", name="base_link", entity="robot"),
            ray_alignment="yaw",
            pattern=GridPatternCfg(size=(0.625, 0.50), resolution=0.0625),
            max_distance=5.0,
            exclude_parent_body=True,
            include_geom_groups=(0,),
          )
        )
      if "knee_height_scan" not in sensor_names:
        extra_sensors.append(
          TerrainHeightSensorCfg(
            name="knee_height_scan",
            frame=tuple(
              ObjRef(type="body", name=f"{leg}_calf", entity="robot")
              for leg in ("FR", "FL", "RR", "RL")
            ),
            ray_alignment="yaw",
            pattern=RingPatternCfg.single_ring(radius=0.05, num_samples=4),
            max_distance=1.0,
            exclude_parent_body=True,
            include_geom_groups=(0,),
            reduction="min",
          )
        )
      if extra_sensors:
        self.scene.sensors = tuple(self.scene.sensors or ()) + tuple(extra_sensors)

      self.observations = deepcopy(self.observations)
      knee_height_term = ObservationTermCfg(
        func=local_mdp.scaled_terrain_height,
        params={"sensor_name": "knee_height_scan", "max_height": 0.5},
      )
      terrain_plane_term = ObservationTermCfg(
        func=local_mdp.body_terrain_plane_features,
        params={"sensor_name": "him_base_height_scan"},
      )
      self.observations["aux_state"] = ObservationGroupCfg(
        terms={
          "foot_contact": ObservationTermCfg(
            func=local_mdp.foot_contact,
            params={"sensor_name": "feet_ground_contact"},
          ),
          "foot_height_scaled": ObservationTermCfg(
            func=local_mdp.scaled_terrain_height,
            params={"sensor_name": "foot_height_scan", "max_height": 0.5},
          ),
          "knee_height_scaled": deepcopy(knee_height_term),
          "terrain_plane_body": deepcopy(terrain_plane_term),
        },
        concatenate_terms=True,
        enable_corruption=False,
        history_length=0,
      )
      if "critic" in self.observations:
        self.observations["critic"].terms["knee_height_scaled"] = knee_height_term
        self.observations["critic"].terms["terrain_plane_body"] = terrain_plane_term

  def validate_task_geometry(self):
    """Reject tasks whose ideal planar command paths cannot fit their patch.

    The bound covers arbitrary initial heading and the actual discrete episode
    duration. It does not guarantee that an erroneous/noisy policy stays inside.
    Called before GPU selection by train and by the LP lifecycle adapter.
    """
    dt = self.sim.mujoco.timestep * self.decimation
    if (not math.isfinite(self.episode_length_s) or self.episode_length_s <= 0
        or not math.isfinite(dt) or dt <= 0):
      raise ValueError("LP task geometry requires positive finite episode duration and timestep")
    steps = math.ceil(self.episode_length_s / dt)
    duration = steps * dt
    reset = self.events["reset_base"].params["pose_range"]
    initial = self.scene.entities["robot"].init_state.pos
    reset_limits = [abs(initial[axis] + value)
                    for axis, name in enumerate(("x", "y"))
                    for value in reset.get(name, (0., 0.))]
    if not all(math.isfinite(value) for value in reset_limits):
      raise ValueError("LP task geometry requires finite reset positions")
    reset_extent = max(reset_limits)
    speed = maximum_planar_command_speed(self.lp_acrl)
    required = 2 * (reset_extent + self.lp_acrl.border_margin + speed * duration)
    geometry = {"episode_steps": steps, "episode_duration_s": duration,
                "max_planar_command_speed_m_s": speed,
                "reset_xy_extent_m": reset_extent, "required_patch_size_m": required}
    if self.lp_acrl.patch_size <= required:
      raise ValueError(
        f"LP task geometry is infeasible: patch_size={self.lp_acrl.patch_size:g} m, "
        f"episode={duration:g} s, maximum planar command speed={speed:.6g} m/s; "
        f"need patch_size > {required:.6f} m including reset range and border margin. "
        "Use a sufficiently large patch (128 m for the default 20 s task), or "
        "explicitly define a shorter episode; do not mark correct tracking as failure."
      )
    generator = self.scene.terrain.terrain_generator
    if generator.size != (self.lp_acrl.patch_size, self.lp_acrl.patch_size):
      raise ValueError("LP task geometry differs from the actual generated map")
    return geometry


def HIMloco_Go2_LPACRL_env_cfg(play: bool = False) -> HIMLpAcrlGo2EnvCfg:
  """Build an independent registered task, reusing only shared HIM physics/terms."""
  base = HIMloco_Go2_env_cfg(play=False)
  # A task failure must enter BOTH PPO's terminal penalty and LP's failure-tail
  # score. The inherited pure-HIM task permits recovery from large tilt and
  # implicitly uses a 10 N thigh threshold, unlike Tracking-v1.1's >70 deg / >1 N
  # failure contract. Correct this independent LP family, not the benchmark or
  # historical pure-HIM task. Keep substep contact history (transient impacts
  # also fail); these are physical failure conditions, not time-limit truncations.
  base.terminations["fell_over"] = TerminationTermCfg(
    func=envs_mdp.bad_orientation,
    params={"limit_angle": math.radians(70.0)},
  )
  base.terminations["illegal_contact_1"].params["force_threshold"] = 1.0
  values = {f.name: getattr(base, f.name) for f in fields(ManagerBasedRlEnvCfg)}
  cfg = HIMLpAcrlGo2EnvCfg(**values)
  cfg.sim.broadphase = "nxn"
  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
  return cfg
