"""Paper-facing conditions and a fully specified local evaluation contract."""

from dataclasses import asdict, dataclass
import hashlib

import numpy as np

from src.benchmarks.blind_loco.protocol import digest, stable_seed


VERSION = "Go2-HIM-Tracking-v1.1"
# Changing the observation window must not also change the RNG namespace.
# v1.1 changes duration/patch size, so old scores are not directly comparable.
TERRAIN_SEED_NAMESPACE = "Go2-HIM-Tracking-v1.0"
TERRAIN_TYPES = ("slopes", "rough_slopes", "stairs", "discrete_obstacles")
LEVELS = (1, 2, 3, 4)
STEP_DT = .02
SETTLE_SECONDS = 1.
DURATION_SECONDS = 10.
PATCH_SIZE = 64.
SPAWN_XY = (4., 0.)
GEOMETRY_SEEDS = 4


@dataclass(frozen=True)
class Condition:
  terrain_type: str
  velocity_type: str
  range_scale: int

  @property
  def name(self):
    return f"{self.terrain_type}_{self.velocity_type}_r{self.range_scale}"

  @property
  def metrics(self):
    if self.velocity_type == "combined":
      return ("linear_error", "angular_error")
    return ("linear_error",) if self.velocity_type == "linear" else ("angular_error",)


def conditions(terrain_types=TERRAIN_TYPES):
  if not terrain_types or len(set(terrain_types)) != len(terrain_types):
    raise ValueError("Select distinct terrain types")
  if any(kind not in TERRAIN_TYPES for kind in terrain_types):
    raise ValueError("Unknown terrain type")
  return tuple(Condition(kind, mode, scale) for kind in terrain_types
               for mode in ("linear", "angular", "combined")
               for scale in ((1, 2) if kind in ("slopes", "rough_slopes") else (1,)))


def severity(level):
  if level not in LEVELS:
    raise ValueError("Evaluation levels must be 1, 2, 3, or 4")
  return {"slope_degrees": 40.*level/9., "roughness_amplitude_m": .01+.07*level/9.,
          "step_height_m": .05+.18*level/9., "obstacle_height_m": .05+.10*level/9.}


def terrain_bank(kind):
  if kind not in TERRAIN_TYPES:
    raise ValueError("Unknown terrain type")
  signs = (1, -1) if kind != "discrete_obstacles" else (1,)
  seeds = range(GEOMETRY_SEEDS) if kind in ("rough_slopes", "discrete_obstacles") else (0,)
  return tuple({"name": f"{kind}_l{level}_s{sign}_g{variant}", "kind": kind,
                "level": level, "sign": sign,
                "seed": stable_seed(TERRAIN_SEED_NAMESPACE, kind, level, sign, variant),
                **severity(level)}
               for level in LEVELS for sign in signs for variant in seeds)


def test_plan(condition, tests, repeat, seed):
  """Global test indices define the dataset; simulator batches only slice it."""
  if tests < 8 or tests % 8:
    raise ValueError("tests must be a positive multiple of 8 for exact level/sign balance")
  bank = terrain_bank(condition.terrain_type)
  groups = {(level, sign): [i for i, t in enumerate(bank) if (t["level"], t["sign"]) == (level, sign)]
            for level in LEVELS for sign in ({t["sign"] for t in bank})}
  indices = np.arange(tests)
  levels = indices % 4 + 1
  signs = np.where((indices//4) % 2 == 0, 1, -1)
  if condition.terrain_type == "discrete_obstacles":
    signs[:] = 1
  types = np.array([groups[int(level), int(sign)][(i//8) % len(groups[int(level), int(sign)])]
                    for i, (level, sign) in enumerate(zip(levels, signs))], dtype=np.int64)
  rng = np.random.default_rng(stable_seed(seed, condition.name, repeat, "commands"))
  commands = rng.uniform([-condition.range_scale, -1., -condition.range_scale],
                         [condition.range_scale, 1., condition.range_scale], (tests, 3)).astype(np.float32)
  if condition.velocity_type == "linear":
    commands[:, 2] = 0.
  elif condition.velocity_type == "angular":
    commands[:, :2] = 0.
  rng = np.random.default_rng(stable_seed(seed, condition.name, repeat, "initial"))
  offsets = rng.uniform(-.025, .025, (tests, 2)).astype(np.float32)
  return commands, offsets, levels, types


def contract(tests=4096, repeats=5, seed=20261010, terrain_types=TERRAIN_TYPES):
  selected = conditions(terrain_types)
  test_plan(selected[0], tests, 0, seed)
  if repeats < 1:
    raise ValueError("repeats must be positive")
  return {"version": VERSION, "tests_per_condition": tests, "trials_per_test": repeats,
          "seed": seed, "conditions": [{**asdict(c), "name": c.name} for c in selected],
          "levels": list(LEVELS), "level_proportions": [.25]*4,
          "terrain_bank": {kind: terrain_bank(kind) for kind in terrain_types},
          "control_dt_s": STEP_DT, "settle_s": SETTLE_SECONDS, "measurement_s": DURATION_SECONDS,
          "patch_size_m": PATCH_SIZE, "platform_width_m": 3., "stair_width_m": .30,
          "spawn_xy_m": list(SPAWN_XY), "spawn_height": "compiled terrain ray maximum over a 0.7m x 0.4m footprint",
          "linear_metric": "time mean of ||v_body_xy - command_xy||_2; equal trial weighting",
          "angular_metric": "time mean of abs(w_body_z - command_yaw); equal trial weighting",
          "sampling": "uniform independent commands; one constant command per trial; vy always [-1,1]",
          "inference": "deterministic actor/source encoder; frozen weights and normalization; no optimizer",
          "physics": "nominal Go2; friction 0.6; no observation noise, pushes, or domain randomization",
          "initialization": "zero root velocities; nominal joints; yaw/pitch zero; spawn (4,0)m from patch center; XY jitter +/-0.025m; 1s zero command",
          "failure": "first tilt>70deg, thigh force>1N, patch exit, or nonfinite physics/observation; no reset samples",
          "censoring": "finite error samples through first failure; always show survival, coverage, and missing trials",
          "uncertainty": "mean plus sample std across evaluation repeats; not independent training seeds",
          "paper_reference": "HIM paper Table 3, Sec.4.1, Appendix A.3 and B.2",
          "paper_confirmed": ["four terrain families", "three velocity modes", "command ranges", "uniform commands",
                              "levels 1..4 equally weighted", "norm-based errors", "4096 x 5 trial count"],
          "local_choices_or_deviations": [
               "机器人/仿真器为 Go2/MuJoCo-Warp，而不是论文的 Aliengo/Isaac Gym。",
               "地形块为 64m，不是论文训练地图的 10m；容纳 10 秒最大速度测试及初始位置偏移。",
               "使用 mjlab 原生金字塔坡、金字塔楼梯和障碍算法；出生位置为中心外 (4,0)m，避免纯转向仅测到中心平台。",
               "随机地形每等级/正反面采用四个固定几何种子；坡和楼梯正面/反面等比例。这些几何分布是本地规定。",
               "10 秒目标指令测量（包括加速）、1 秒零指令站立初始化、初态、名义动力学和失败处理是本地固定协议；论文 B.2 未规定这些秒数。",
               "等级物理参数采用 A.3 的角度公式 40*level/9 度；作者代码采用坡度梯度公式，二者不等价。",
               "五轮评测各自重采样指令/初态，保持等级分配；原文未明确五次试验是否使用相同指令。"]}


def contract_sha(value):
  return digest(value)


def command_sha(command):
  command = np.ascontiguousarray(command, dtype=np.float32)
  result = hashlib.sha256()
  result.update(str(command.shape).encode())
  result.update(str(command.dtype).encode())
  result.update(command.tobytes())
  return result.hexdigest()


def execution_sha(snapshot, batch_size):
  return digest({"packages": snapshot["packages"], "python": snapshot["python"],
                 "torch_cuda": snapshot["torch_cuda"], "device": snapshot["device"],
                 "robot": snapshot["robot_asset_sha256"],
                 "evaluator": {name: sha for name, sha in snapshot["source_sha256"].items()
                               if "/benchmarks/" in name},
                 "batch_size": batch_size})
