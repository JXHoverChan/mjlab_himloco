"""Exact-input capture and CPU replay of one complete HIM auxiliary update.

This module is opt-in instrumentation, not a training algorithm or a stabilizer.
It never reconstructs a clean teacher observation from a noisy actor history.
A replay isolates the actual velocity + contrastive + prototype/Adam update; it
is not a locomotion benchmark or a bitwise reproduction of GPU TF32 arithmetic.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "HIM-auxiliary-snapshot-v1"
CORE_FILES = (
    "src/tasks/velocity/rl/himactor.py",
    "src/tasks/velocity/rl/himencoder.py",
    "src/tasks/velocity/rl/himppo.py",
    "src/tasks/velocity/rl/himstorage.py",
    "src/experiment_control/him_auxiliary_audit.py",
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    return copy.deepcopy(value)


def _finite(value):
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("Nonfinite snapshot input/state; retain the numerical failure, not a drift score")
    elif isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _finite(item)


def _same(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(_same(v, right[k]) for k, v in left.items())
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


def _configuration(cfg):
    # This is the complete PRE-construction configuration, not the config mutated
    # in-place by HIM_PPO.construct_algorithm(). Only data may be serialized.
    cfg = json.loads(json.dumps(cfg, allow_nan=False))
    algorithm = cfg["algorithm"]
    expected = {
        "class_name": "src.tasks.velocity.rl.himppo:HIM_PPO",
        "source_encoder": "src.tasks.velocity.rl.himencoder:HIMEncoder",
        "target_encoder": "src.tasks.velocity.rl.himencoder:HIMEncoder",
    }
    if algorithm["class_name"] != expected["class_name"]:
        raise ValueError("Explicit HIM_PPO adapter required")
    for name in ("source_encoder", "target_encoder"):
        if algorithm[name]["class_name"] != expected[name]:
            raise ValueError("Explicit HIMEncoder adapter required")
    if (cfg["actor"]["class_name"] != "src.tasks.velocity.rl.himactor:HIMActor"
            or cfg["critic"]["class_name"] != "MLPModel"):
        raise ValueError("Unsupported actor/critic adapter")
    if algorithm.get("rnd_cfg") is not None or algorithm.get("symmetry_cfg") is not None or cfg.get("multi_gpu"):
        raise ValueError("This audit supports the current single-GPU HIM route only")
    return cfg


def _validate_data(data, cfg):
    name = cfg["algorithm"]["source_obs_group"]
    history = data["observations"][name]
    n = len(history)
    if history.ndim != 3 or history.shape[-1] != 47 or n < 1:
        raise ValueError("Expected the actual [batch,history,47] blind actor input")
    teacher = data["next_target_observations"]
    velocity = data["velocity_targets"]
    if teacher.shape != (n, 45) or velocity.shape != (n, 3):
        raise ValueError("The actual clean 45-D NEXT teacher input and 3-D NEXT root velocity are required")
    if data["dones"].shape != (n, 1) or not ((data["dones"] == 0) | (data["dones"] == 1)).all():
        raise ValueError("Preserve the actual [batch,1] binary reset-boundary mask")
    if not torch.equal(teacher[:, -3:], velocity):
        raise ValueError("Teacher and velocity head do not describe the same next physical state")
    probe = data["probe_observations"][name]
    if probe.ndim != 3 or probe.shape[1:] != history.shape[1:] or len(probe) < 1:
        raise ValueError("Invalid fixed policy probe history")
    _finite(data)


def capture_auxiliary_snapshot(algorithm, batch, agent_cfg, output_dir, *, context, probe_observations=None):
    """Capture immediately AFTER LR sync and BEFORE the real auxiliary step.

    No algorithm state, gradients, normalizers, counters or random generator is
    advanced. The caller explicitly identifies real-rollout versus unit-fixture
    evidence. This function is not installed in any active training process.
    """
    cfg = _configuration(agent_cfg)
    if context.get("evidence_kind") not in ("real_rollout", "synthetic_unit_fixture"):
        raise ValueError("Declare whether these are real physical inputs or a synthetic unit fixture")
    if context.get("capture_boundary") != "after_lr_sync_before_auxiliary_step":
        raise ValueError("The LR/optimizer boundary must be explicitly identified")
    if algorithm.actor is not algorithm.get_policy():
        raise ValueError("Compiled actor capture needs an explicit adapter, not an implicit precision change")
    if any(p.device.type == "cuda" for p in algorithm.source_encoder.parameters()):
        from src.experiment_control.server_runtime import require_server_workspace
        require_server_workspace(ROOT)
    expected_scalars = ("temperature", "sinkhorn_epsilon", "sinkhorn_iterations",
                        "estimation_loss_coef", "swap_loss_coef", "encoder_max_grad_norm")
    for name in expected_scalars:
        if cfg["algorithm"][name] != getattr(algorithm, name):
            raise ValueError(f"Saved construction metadata differs from the actual {name}")
    if algorithm._encoder_follows_ppo != (cfg["algorithm"]["encoder_learning_rate"] is None):
        raise ValueError("Saved encoder learning-rate mode differs")
    expected_lr = algorithm.learning_rate if algorithm._encoder_follows_ppo else algorithm.encoder_learning_rate
    if any(group["lr"] != expected_lr for group in algorithm.encoder_optimizer.param_groups):
        raise ValueError("Capture must occur after the production LR synchronization")
    observations = {k: _cpu_tree(v) for k, v in batch.observations.items()}
    if probe_observations is None:
        probe = observations
        probe_role = "same_minibatch_sensitivity_not_held_out_performance"
    else:
        probe = {k: _cpu_tree(v) for k, v in probe_observations.items()}
        probe_role = "caller_supplied_fixed_inputs_no_independence_claim"
    package = {
        "agent_cfg": cfg,
        "learner_state": _cpu_tree(algorithm.save()),
        "observations": observations,
        "observation_template": {k: v[:1].clone() for k, v in observations.items()},
        # These are copied from storage, never synthesized from actor history.
        "next_target_observations": _cpu_tree(batch.next_target_observations),
        "velocity_targets": _cpu_tree(batch.velocity_targets),
        "dones": _cpu_tree(batch.dones),
        "probe_observations": probe,
        "training_modes": {name: getattr(algorithm, name).training for name in
                           ("actor", "critic", "source_encoder", "target_encoder")},
    }
    _validate_data(package, cfg)
    _finite(package["learner_state"])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    temp = output / "bundle.pt.tmp"
    torch.save(package, temp)
    temp.replace(output / "bundle.pt")
    manifest = {
        "schema": SCHEMA, "context": json.loads(json.dumps(context, allow_nan=False)),
        "bundle_sha256": _sha(output / "bundle.pt"),
        "source_sha256": {p: _sha(ROOT / p) for p in CORE_FILES},
        "rsl_rl_version": importlib.metadata.version("rsl-rl-lib"),
        "torch_version": str(torch.__version__),
        "batch_size": len(package["dones"]),
        "valid_nonterminal_pairs": int((~package["dones"].bool()).sum()),
        "probe_role": probe_role,
        "cpu_copy_only_no_training_step": True,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def _restore(package):
    from src.tasks.velocity.rl.himppo import HIM_PPO
    template = TensorDict(package["observation_template"], batch_size=[1])
    # Preserve caller CPU randomness; CPU construction never touches a GPU.
    with torch.random.fork_rng(devices=[]):
        algorithm = HIM_PPO.construct_algorithm(template, SimpleNamespace(num_envs=1, num_actions=12),
                                                copy.deepcopy(package["agent_cfg"]), "cpu")
    algorithm.load(copy.deepcopy(package["learner_state"]), load_cfg=None, strict=True)
    for name in ("actor", "critic", "target_encoder", "source_encoder"):
        getattr(algorithm, name).train(package["training_modes"][name])
    # Loading must not silently reinterpret the captured optimizer/LR boundary.
    if not _same(algorithm.save(), package["learner_state"]):
        raise ValueError("Restored learner is not exactly the captured pre-update state")
    return algorithm


def _policy_parameters(algorithm, observations):
    with torch.inference_mode():
        latent = algorithm.actor.get_latent(observations)
        output = algorithm.actor.mlp(latent)
        algorithm.actor.distribution.update(output)
        return tuple(p.clone() for p in algorithm.actor.output_distribution_params)


def _kl_summary(algorithm, before, after):
    kl = algorithm.actor.get_kl_divergence(before, after).double()
    if not torch.isfinite(kl).all():
        raise ValueError("Nonfinite policy sensitivity; do not emit a passing score")
    return {"mean": float(kl.mean()), "median": float(kl.median()),
            "p95": float(torch.quantile(kl, .95)), "max": float(kl.max()),
            "mean_absolute_action_change": float((after[0] - before[0]).abs().mean())}


def replay_auxiliary_snapshot(snapshot_dir, output_dir):
    """CPU-only replay of the original full auxiliary method, with a zero-LR control."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' explicitly; this replay must not use a local GPU")
    snapshot, output = Path(snapshot_dir), Path(output_dir)
    manifest = json.loads((snapshot / "manifest.json").read_text())
    if manifest["schema"] != SCHEMA or manifest["bundle_sha256"] != _sha(snapshot / "bundle.pt"):
        raise ValueError("Snapshot schema or content identity differs")
    for relative in CORE_FILES:
        if manifest["source_sha256"][relative] != _sha(ROOT / relative):
            raise ValueError(f"Numerical source identity differs: {relative}")
    if manifest["rsl_rl_version"] != importlib.metadata.version("rsl-rl-lib"):
        raise ValueError("rsl_rl dependency identity differs")
    package = torch.load(snapshot / "bundle.pt", map_location="cpu", weights_only=True)
    package["agent_cfg"] = _configuration(package["agent_cfg"])
    _validate_data(package, package["agent_cfg"])
    # The reset mask is numerical evidence; manifest counts are only an index.
    # Recompute before constructing any learner or emitting a mechanism verdict.
    batch_size = len(package["dones"])
    valid = int((~package["dones"].bool()).sum())
    for field, actual in (("batch_size", batch_size), ("valid_nonterminal_pairs", valid)):
        if type(manifest.get(field)) is not int or manifest[field] != actual:
            raise ValueError(f"Snapshot metadata counts differ from the actual reset mask: {field}")
    _finite(package["learner_state"])
    algorithm = _restore(package)
    batch = SimpleNamespace(observations=TensorDict(package["observations"], batch_size=[batch_size]),
                            dones=package["dones"], next_target_observations=package["next_target_observations"],
                            velocity_targets=package["velocity_targets"])
    name = algorithm.source_obs_group
    probe = TensorDict(package["probe_observations"], batch_size=[len(package["probe_observations"][name])])
    before_state = _cpu_tree(algorithm.save())
    before = _policy_parameters(algorithm, probe)
    repeat = _policy_parameters(algorithm, probe)
    if not _same(before_state, algorithm.save()) or not _same(before, repeat):
        raise ValueError("Policy observation changed the restored model")
    estimate, swap = algorithm._update_encoders(batch)
    after = _policy_parameters(algorithm, probe)
    after_state = _cpu_tree(algorithm.save())
    # No PPO step and no normalization update is permitted in this isolation.
    for key in ("critic_state_dict", "ppo_optimizer_state_dict"):
        if not _same(before_state[key], after_state[key]):
            raise ValueError("An auxiliary-only replay changed PPO/critic state")
    trainable_source_prefixes = (
        "source_encoder.mlp.",
        "source_encoder.velocity_conv.",
        "source_encoder.velocity_mlp.",
    )
    for key, value in before_state["actor_state_dict"].items():
        if not key.startswith(trainable_source_prefixes) and not _same(value, after_state["actor_state_dict"][key]):
            raise ValueError("Auxiliary-only replay changed policy weights or normalization")
    for key, value in before_state["target_encoder_state_dict"].items():
        if key.startswith("obs_normalizer.") and not _same(value, after_state["target_encoder_state_dict"][key]):
            raise ValueError("Teacher normalization changed")
    _finite(after_state)
    # Falsification control: the same full objective and Adam moments, but no
    # parameter displacement. This is a diagnostic, never a production setting.
    control = _restore(package)
    for group in control.encoder_optimizer.param_groups:
        group["lr"] = 0.
    control_before = _policy_parameters(control, probe)
    control._update_encoders(batch)
    control_after = _policy_parameters(control, probe)
    if not _same(control_before, control_after):
        raise ValueError("Zero-LR control moved the policy")
    result = {
        "status": "passed" if valid else "no_nonterminal_pairs",
        "schema": SCHEMA, "cpu_only": True, "evidence_kind": manifest["context"]["evidence_kind"],
        "snapshot_manifest_sha256": _sha(snapshot / "manifest.json"), "bundle_sha256": manifest["bundle_sha256"],
        "batch_size": batch_size, "valid_nonterminal_pairs": valid,
        "losses": {"velocity_mse": float(estimate), "contrastive_swap": float(swap)},
        "policy_distribution_kl": _kl_summary(algorithm, before, after),
        "zero_lr_control_kl": _kl_summary(control, control_before, control_after),
        "encoder_learning_rates": [g["lr"] for g in algorithm.encoder_optimizer.param_groups],
        "ppo_policy_critic_optimizer_and_normalization_unchanged": True,
        "changed": {key: not _same(before_state[key], after_state[key]) for key in
                    ("actor_state_dict", "target_encoder_state_dict", "prototypes", "encoder_optimizer_state_dict")},
        "scope": "One exact-input full HIM auxiliary update on CPU, isolated from PPO and environment; not closed-loop performance or bitwise GPU arithmetic.",
        "torch_capture_version": manifest["torch_version"], "torch_replay_version": str(torch.__version__),
        "probe_role": manifest["probe_role"],
    }
    output.mkdir(parents=True, exist_ok=False)
    torch.save(after_state, output / "after_state.pt")
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
