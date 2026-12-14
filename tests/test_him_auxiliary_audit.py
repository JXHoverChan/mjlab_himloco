"""Synthetic CPU interface fixtures, explicitly NOT real learning evidence."""
from copy import deepcopy
from dataclasses import asdict
import json
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from src.experiment_control.him_auxiliary_audit import capture_auxiliary_snapshot, replay_auxiliary_snapshot, _same
from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_him_runner_cfg
from src.tasks.velocity.rl.himppo import HIM_PPO


@pytest.fixture
def fixture():
    torch.set_num_threads(2)
    torch.manual_seed(81)
    cfg = asdict(unitree_go2_him_runner_cfg())
    cfg["num_steps_per_env"] = 2
    for name in ("actor", "critic"):
        cfg[name]["hidden_dims"] = (16,)
    for name in ("source_encoder", "target_encoder"):
        cfg["algorithm"][name]["hidden_dims"] = (16,)
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=1, schedule="fixed")
    def obs():
        v = torch.randn(4, 3)
        return TensorDict({"actor": torch.randn(4, 5, 47), "critic": torch.randn(4, 64),
                           "target_encoder": torch.cat((torch.randn(4, 42), v), -1), "velocity": v}, batch_size=[4])
    current = obs()
    alg = HIM_PPO.construct_algorithm(current, SimpleNamespace(num_envs=4, num_actions=12), deepcopy(cfg), "cpu")
    with torch.no_grad():
        for step in range(2):
            alg.act(current)
            current = obs()
            alg.process_env_step(current, torch.ones(4), torch.tensor([step == 1, False, False, False]), {})
        alg.compute_returns(current)
    batch = next(alg.storage.mini_batch_generator(1, 1))
    # Prime genuine Adam moments rather than testing only a fresh optimizer.
    alg._update_encoders(batch)
    context = {"evidence_kind": "synthetic_unit_fixture", "capture_boundary": "after_lr_sync_before_auxiliary_step"}
    return alg, batch, cfg, context


def capture(tmp_path, fixture):
    alg, batch, cfg, context = fixture
    path = tmp_path / "snapshot"
    capture_auxiliary_snapshot(alg, batch, cfg, path, context=context)
    return path


def test_capture_is_observational_and_preserves_real_teacher_not_actor_approximation(tmp_path, fixture):
    alg, batch, cfg, context = fixture
    before = deepcopy(alg.save()); rng = torch.get_rng_state().clone()
    path = capture(tmp_path, fixture)
    assert _same(before, alg.save()) and torch.equal(rng, torch.get_rng_state())
    saved = torch.load(path / "bundle.pt", weights_only=True)
    assert torch.equal(saved["next_target_observations"], batch.next_target_observations)
    assert torch.equal(saved["velocity_targets"], batch.velocity_targets)
    assert not torch.equal(saved["next_target_observations"][:, :3], saved["observations"]["actor"][:, -1, :3])
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["valid_nonterminal_pairs"] == 7
    assert manifest["context"]["evidence_kind"] == "synthetic_unit_fixture"
    with pytest.raises(FileExistsError):
        capture_auxiliary_snapshot(alg, batch, cfg, path, context=context)


def test_full_replay_matches_direct_production_method_with_all_objectives_and_adam_state(tmp_path, fixture, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    alg, batch, cfg, context = fixture
    path = capture(tmp_path, fixture)
    before = deepcopy(alg.save())
    expected_loss = alg._update_encoders(batch)
    expected = deepcopy(alg.save())
    result = replay_auxiliary_snapshot(path, tmp_path / "replay")
    saved = torch.load(tmp_path / "replay/after_state.pt", weights_only=True)
    assert _same(saved, expected)
    assert result["losses"] == {"velocity_mse": float(expected_loss[0]), "contrastive_swap": float(expected_loss[1])}
    assert all(result["changed"].values())
    assert result["ppo_policy_critic_optimizer_and_normalization_unchanged"]
    assert result["zero_lr_control_kl"]["max"] == 0
    assert result["policy_distribution_kl"]["mean"] > 0
    assert result["evidence_kind"] == "synthetic_unit_fixture"
    assert _same(before["ppo_optimizer_state_dict"], expected["ppo_optimizer_state_dict"])


def test_replay_requires_explicit_cpu_only_environment(tmp_path, fixture, monkeypatch):
    path = capture(tmp_path, fixture)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="local GPU"):
        replay_auxiliary_snapshot(path, tmp_path / "replay")


def test_missing_or_misaligned_clean_teacher_is_rejected_before_recording(tmp_path, fixture):
    alg, batch, cfg, context = fixture
    batch.next_target_observations = batch.next_target_observations.clone()
    batch.next_target_observations[0, -1] += 1
    with pytest.raises(ValueError, match="same next physical state"):
        capture_auxiliary_snapshot(alg, batch, cfg, tmp_path / "bad", context=context)
    assert not (tmp_path / "bad").exists()


def test_configuration_must_describe_actual_learner_not_an_invented_recipe(tmp_path, fixture):
    alg, batch, cfg, context = fixture
    cfg["algorithm"]["swap_loss_coef"] += 1
    with pytest.raises(ValueError, match="swap_loss_coef"):
        capture_auxiliary_snapshot(alg, batch, cfg, tmp_path / "bad", context=context)


@pytest.mark.parametrize("field", ["bundle", "source"])
def test_tampering_with_content_or_numerical_source_is_rejected(tmp_path, fixture, monkeypatch, field):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    path = capture(tmp_path, fixture)
    if field == "bundle":
        with (path / "bundle.pt").open("ab") as stream:
            stream.write(b"tampered")
    else:
        p = path / "manifest.json"; data = json.loads(p.read_text())
        data["source_sha256"]["src/tasks/velocity/rl/himppo.py"] = "0" * 64
        p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="identity"):
        replay_auxiliary_snapshot(path, tmp_path / "replay")


def test_all_terminal_batch_reports_no_pairs_not_a_successful_mechanism_measurement(tmp_path, fixture, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    alg, batch, cfg, context = fixture
    batch.dones.fill_(1)
    path = capture(tmp_path, fixture)
    result = replay_auxiliary_snapshot(path, tmp_path / "replay")
    assert result["status"] == "no_nonterminal_pairs"
    assert result["valid_nonterminal_pairs"] == 0
    assert not any(result["changed"].values())
    assert result["policy_distribution_kl"]["max"] == 0


@pytest.mark.parametrize("field,value", [
    ("valid_nonterminal_pairs", 0),
    ("valid_nonterminal_pairs", True),
    ("batch_size", 9),
    ("batch_size", 8.0),
])
def test_manifest_counts_are_recomputed_from_real_reset_mask_before_replay(
    tmp_path, fixture, monkeypatch, field, value
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    path = capture(tmp_path, fixture)
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest[field] = value
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="metadata counts"):
        replay_auxiliary_snapshot(path, tmp_path / "replay")
    assert not (tmp_path / "replay").exists()


def test_terminal_snapshot_cannot_be_relabelled_as_valid_measurement(tmp_path, fixture, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    fixture[1].dones.fill_(1)
    path = capture(tmp_path, fixture)
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["valid_nonterminal_pairs"] = 8
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="metadata counts"):
        replay_auxiliary_snapshot(path, tmp_path / "replay")
    assert not (tmp_path / "replay").exists()



def test_cli_replays_complete_snapshot_using_documented_positional_interface(tmp_path, fixture):
    import os
    import subprocess
    import sys

    path = capture(tmp_path, fixture)
    output = tmp_path / "cli_replay"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    process = subprocess.run(
        [sys.executable, "-m", "scripts.replay_him_auxiliary", str(path), "--output-dir", str(output)],
        env=env, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    result = json.loads((output / "result.json").read_text())
    assert result["status"] == "passed"
    assert result["cpu_only"] and result["evidence_kind"] == "synthetic_unit_fixture"
    assert result["valid_nonterminal_pairs"] == 7
    assert result["zero_lr_control_kl"]["max"] == 0
