"""Paper-facing contracts; run with unittest, without training or a GPU."""

from pathlib import Path
from contextlib import closing
import json
import sqlite3
import tempfile
import unittest

import mujoco
import numpy as np
import torch

from src.benchmarks.blind_loco.metrics import tracking_errors
from src.benchmarks.blind_loco.policy import sha_file
from src.benchmarks.blind_loco.report import write_json
from src.benchmarks.him_tracking.protocol import (
  DURATION_SECONDS, STEP_DT, PATCH_SIZE, SPAWN_XY,
  Condition, command_sha, conditions, contract, contract_sha, execution_sha, severity, terrain_bank, test_plan as build_test_plan,
)
from src.benchmarks.him_tracking.results import (
  SCHEMA, compare_runs, create_report, open_results, store, table_rows, verify_run,
)
from src.benchmarks.him_tracking.terrains import TrackingTerrainCfg, make_environment_cfg, spawn_offsets


class ProtocolTests(unittest.TestCase):
  def test_eighteen_conditions_and_twenty_four_metric_rows_match_table_three(self):
    entries = conditions()
    self.assertEqual(len(entries), 18)
    self.assertEqual(sum(len(entry.metrics) for entry in entries), 24)
    self.assertEqual([len(conditions((kind,))) for kind in
                      ("slopes", "rough_slopes", "stairs", "discrete_obstacles")], [6, 6, 3, 3])
    self.assertEqual(contract()["tests_per_condition"], 4096)
    self.assertEqual(contract()["trials_per_test"], 5)
    self.assertEqual(len(entries)*4096*5, 368640)

  def test_fixed_ten_second_window_and_patch_contain_ideal_max_speed_path(self):
    spec = contract()
    self.assertEqual(spec["measurement_s"], 10.)
    self.assertEqual(spec["settle_s"], 1.)  # zero command, not command warmup
    self.assertEqual(round(DURATION_SECONDS / STEP_DT), 500)
    # Even a curved ideal trajectory cannot exceed its travelled arc length.
    distance = np.linalg.norm([2., 1.]) * DURATION_SECONDS
    self.assertLess(max(map(abs, SPAWN_XY)) + .025 + distance, PATCH_SIZE / 2 - .5)

  def test_exactly_one_quarter_of_tests_at_each_level(self):
    for condition in conditions():
      _, _, levels, types = build_test_plan(condition, 4096, 0, 91)
      np.testing.assert_array_equal(np.bincount(levels)[1:], [1024]*4)
      bank = terrain_bank(condition.terrain_type)
      self.assertTrue(all(bank[t]["level"] == int(level) for t, level in zip(types, levels)))
      if condition.terrain_type != "discrete_obstacles":
        self.assertEqual(sum(bank[t]["sign"] > 0 for t in types), 2048)

  def test_ranges_expand_only_vx_and_yaw_and_inactive_axes_are_zero(self):
    linear, _, _, _ = build_test_plan(Condition("slopes", "linear", 2), 4096, 0, 3)
    angular, _, _, _ = build_test_plan(Condition("slopes", "angular", 2), 4096, 0, 3)
    combined, _, _, _ = build_test_plan(Condition("slopes", "combined", 2), 4096, 0, 3)
    self.assertTrue((linear[:, 2] == 0).all())
    self.assertTrue((angular[:, :2] == 0).all())
    self.assertLessEqual(np.abs(combined[:, 1]).max(), 1.)
    self.assertGreater(np.abs(combined[:, 0]).max(), 1.9)
    self.assertGreater(np.abs(combined[:, 2]).max(), 1.9)
    np.testing.assert_array_equal(combined, build_test_plan(Condition("slopes", "combined", 2), 4096, 0, 3)[0])

  def test_severity_comes_from_appendix_a_three_not_training_config(self):
    low, high = severity(1), severity(4)
    self.assertAlmostEqual(low["step_height_m"], .07)
    self.assertAlmostEqual(high["step_height_m"], .13)
    self.assertAlmostEqual(high["slope_degrees"], 17.7777777778)
    self.assertAlmostEqual(high["roughness_amplitude_m"], .0411111111)
    self.assertAlmostEqual(high["obstacle_height_m"], .0944444444)

  def test_invalid_allocation_and_unknown_terrain_rejected(self):
    for kwargs in ({"tests": 7}, {"tests": 12}, {"repeats": 0},
                   {"terrain_types": ("flat",)}, {"terrain_types": ("slopes", "slopes")}):
      with self.assertRaises(ValueError):
        contract(**kwargs)

  def test_error_is_mean_of_norms_not_reward_or_root_mean_square(self):
    linear, angular = tracking_errors(torch.tensor([[3., 4.], [0., 0.]]),
                                     torch.tensor([.2, -.2]), torch.zeros(2, 3))
    self.assertEqual(float(linear.mean()), 2.5)
    self.assertAlmostEqual(float(angular.mean()), .2)


class TerrainTests(unittest.TestCase):
  def test_all_four_families_compile_at_highest_severity(self):
    for kind in ("slopes", "rough_slopes", "stairs", "discrete_obstacles"):
      bank = [p for p in terrain_bank(kind) if p["level"] == 4]
      for p in (bank[0], bank[-1]):
        with self.subTest(kind=kind, sign=p["sign"]):
          spec = mujoco.MjSpec()
          spec.worldbody.add_body(name="terrain")
          output = TrackingTerrainCfg(parameters=p, size=(40., 40.)).function(0., spec, np.random.default_rng(0))
          model = spec.compile()
          self.assertTrue(np.isfinite(output.origin).all())
          self.assertGreater(model.ngeom, 0)
          data = mujoco.MjData(model)
          mujoco.mj_forward(model, data)
          distance = mujoco.mj_ray(model, data, np.array([20., 20., 30.]),
                                   np.array([0., 0., -1.]), None, 1, -1, np.array([-1], dtype=np.int32))
          self.assertGreater(distance, 0)
          center_height = 30.-distance
          if kind == "rough_slopes":
            self.assertGreaterEqual(output.origin[2]+1e-6, center_height)
            self.assertLessEqual(output.origin[2]-center_height,
                                 2*p["roughness_amplitude_m"]+.005)
          else:
            self.assertAlmostEqual(center_height, output.origin[2], delta=.005)

  def test_environment_has_no_reward_or_training_curriculum(self):
    cfg = make_environment_cfg(terrain_bank("slopes"), 8, 5, 1)
    self.assertFalse(cfg.rewards)
    self.assertFalse(cfg.curriculum)
    self.assertFalse(cfg.terminations)
    self.assertFalse(cfg.auto_reset)
    self.assertEqual(cfg.observations["actor"].history_length, 5)

  def test_initial_pose_is_on_the_slope_or_stairs_not_the_center_platform(self):
    for kind in ("slopes", "stairs"):
      bank = terrain_bank(kind)
      offsets = spawn_offsets(bank, np.array([0, 1]), np.zeros((2, 2)))
      np.testing.assert_array_equal(offsets[:, :2], [[4., 0.], [4., 0.]])
      self.assertTrue((np.abs(offsets[:, 2]) > 0).all())
      for terrain_type in (0, 1):
        neighboring = spawn_offsets(bank, np.array([terrain_type, terrain_type]),
                                    np.array([[-.25, 0.], [.25, 0.]]))
        outward_change = neighboring[1, 2]-neighboring[0, 2]
        self.assertLess(outward_change*bank[terrain_type]["sign"], 0.)

  def test_apply_saved_phase_observation_matches_checkpoint_contract(self):
    from src.benchmarks.blind_loco.environment import phase as legacy_bench_phase
    from src.tasks.velocity.mdp.observations import adaptive_gait_phase, apply_saved_phase_observation

    cfg = make_environment_cfg(terrain_bank("slopes"), 8, 5, 1)
    self.assertEqual(apply_saved_phase_observation(cfg, None), "fixed_default")
    self.assertIs(cfg.observations["actor"].terms["phase"].func, legacy_bench_phase)

    saved_fixed = {"observations": {"actor": {"terms": {"phase": {"func": "src.tasks.velocity.mdp.observations:phase_for_commanded_motion"}}}}}
    self.assertEqual(apply_saved_phase_observation(cfg, saved_fixed), "fixed_default")
    self.assertIs(cfg.observations["actor"].terms["phase"].func, legacy_bench_phase)

    saved_adaptive = {
      "observations": {
        "actor": {
          "terms": {
            "phase": {
              "func": "src.tasks.velocity.mdp.observations:adaptive_gait_phase",
              "params": {
                "command_name": "twist",
                "freq_base": 1.80,
                "freq_vel_gain": 0.80,
                "freq_min": 1.80,
                "freq_max": 3.50,
                "yaw_speed_radius": 0.30,
              },
            }
          }
        }
      }
    }
    self.assertEqual(apply_saved_phase_observation(cfg, saved_adaptive), "adaptive_gait_phase")
    self.assertIs(cfg.observations["actor"].terms["phase"].func, adaptive_gait_phase)
    self.assertAlmostEqual(cfg.observations["actor"].terms["phase"].params["freq_base"], 1.80)


def fixture_rows(protocol):
  for entry in protocol["conditions"]:
    condition = Condition(entry["terrain_type"], entry["velocity_type"], entry["range_scale"])
    for repeat in range(protocol["trials_per_test"]):
      commands, _, _, types = build_test_plan(condition, protocol["tests_per_condition"], repeat, protocol["seed"])
      bank = terrain_bank(condition.terrain_type)
      for test in range(protocol["tests_per_condition"]):
        yield {"condition": entry["name"], "repeat": repeat, "test": test, "level": test % 4+1,
               "terrain": bank[types[test]]["name"], "initial_sha": f"initial{test}",
               "command_sha": command_sha(commands[test]),
               **dict(zip(("cmd_vx", "cmd_vy", "cmd_yaw"), commands[test].astype(float))),
               "linear_error": .1+.2*repeat,
               "angular_error": .04+.04*repeat, "samples": round(protocol["measurement_s"] / protocol["control_dt_s"]), "survival": 1, "failure": "", "end_time_s": protocol["measurement_s"]}


class TableTests(unittest.TestCase):
  def test_mean_and_repeat_std_and_combined_two_rows(self):
    protocol = contract(tests=8, repeats=2, terrain_types=("stairs",))
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    store(db, list(fixture_rows(protocol)))
    rows = table_rows(db, protocol)
    self.assertEqual(len(rows), 4)
    self.assertEqual([r["metric"] for r in rows], ["linear_error", "angular_error", "linear_error", "angular_error"])
    self.assertAlmostEqual(rows[0]["error"], .2)
    self.assertAlmostEqual(rows[0]["repeat_std"], .1414213562)
    self.assertEqual(rows[0]["trials"], 16)
    self.assertEqual(rows[0]["coverage"], 1.)
    db.close()

  def test_missing_trials_are_not_silently_replaced_by_zero(self):
    protocol = contract(tests=8, repeats=1, terrain_types=("stairs",))
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    rows = list(fixture_rows(protocol))
    rows[0].update(samples=0, linear_error=None, angular_error=None, survival=0, failure="tilt")
    store(db, rows)
    table = table_rows(db, protocol)[0]
    self.assertEqual(table["measured_trials"], 7)
    self.assertAlmostEqual(table["error"], .1)
    self.assertEqual(table["survival"], .875)
    self.assertEqual(table["coverage"], .875)
    db.close()

  def build_run(self, directory):
    directory.mkdir()
    checkpoint = directory/"model.pt"
    checkpoint.write_bytes(b"fixture checkpoint")
    agent = directory/"agent_config.yaml"
    agent.write_text("fixture: metadata\n")
    source = directory/"source_snapshot/src/benchmarks/him_tracking/protocol.py"
    source.parent.mkdir(parents=True)
    source.write_text("# fixture source\n")
    software = {"packages": {}, "python": "fixture", "torch_cuda": "fixture", "device": "cpu",
                "source_sha256": {"src/benchmarks/him_tracking/protocol.py": sha_file(source)},
                "robot_asset_sha256": {}}
    protocol = contract(tests=8, repeats=2, terrain_types=("stairs",))
    manifest = {"status": "complete", "policy_unchanged": True, "label": "baseline",
                "checkpoint": {"path": str(checkpoint), "sha256": sha_file(checkpoint),
                               "agent_config_sha256": sha_file(agent)},
                "protocol": protocol, "protocol_sha256": contract_sha(protocol),
                "execution_sha256": execution_sha(software, 8), "batch_size": 8,
                "software": software, "compiled_physics": {}, "trials": 48}
    db = open_results(directory/"trials.sqlite")
    db.executescript(SCHEMA)
    store(db, list(fixture_rows(protocol)))
    create_report(directory, db, manifest)
    db.close()
    write_json(directory/"protocol.json", protocol)
    write_json(directory/"manifest.json", manifest)
    write_json(directory/"artifact_manifest.json", {
      str(p.relative_to(directory)): sha_file(p) for p in directory.rglob("*")
      if p.is_file() and p.name != "artifact_manifest.json"})

  def test_verify_and_self_comparison_and_tampered_data_rejected(self):
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp)
      directory = root/"run"
      self.build_run(directory)
      self.assertEqual(verify_run(directory)["trials"], 48)
      delta = compare_runs(directory, directory, root/"comparison")
      self.assertTrue(all(row["delta_error"] == 0 for row in delta))
      with open_results(directory/"trials.sqlite") as db:
        db.execute("UPDATE trials SET linear_error = 9.")
      with self.assertRaisesRegex(ValueError, "Artifact digest mismatch"):
        verify_run(directory)

  def test_seeded_commands_are_checked_even_if_artifact_digest_is_updated(self):
    with tempfile.TemporaryDirectory() as temp:
      directory = Path(temp)/"run"
      self.build_run(directory)
      with closing(open_results(directory/"trials.sqlite")) as db, db:
        db.execute("UPDATE trials SET cmd_vx = 99. WHERE test = 0")
      hashes = json.loads((directory/"artifact_manifest.json").read_text())
      hashes["trials.sqlite"] = sha_file(directory/"trials.sqlite")
      write_json(directory/"artifact_manifest.json", hashes)
      with self.assertRaisesRegex(ValueError, "command differs"):
        verify_run(directory)

  def test_archived_source_is_checked_against_original_source_digest(self):
    with tempfile.TemporaryDirectory() as temp:
      directory = Path(temp)/"run"
      self.build_run(directory)
      relative = "source_snapshot/src/benchmarks/him_tracking/protocol.py"
      (directory/relative).write_text("# changed source\n")
      hashes = json.loads((directory/"artifact_manifest.json").read_text())
      hashes[relative] = sha_file(directory/relative)
      write_json(directory/"artifact_manifest.json", hashes)
      with self.assertRaisesRegex(ValueError, "Source snapshot differs"):
        verify_run(directory)

  def test_html_groups_terrain_and_separates_combined_metrics(self):
    with tempfile.TemporaryDirectory() as temp:
      directory = Path(temp)/"run"
      self.build_run(directory)
      html = (directory/"tracking_table.html").read_text()
      self.assertEqual(html.count("class='terrain'"), 1)
      self.assertIn("rowspan='4'", html)
      self.assertEqual(html.count("class='mode'"), 3)
      self.assertIn("组合运动", html)


if __name__ == "__main__":
  unittest.main()
