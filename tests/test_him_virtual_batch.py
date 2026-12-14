"""Pure CPU tests for virtual-batch rollout chunking and gradient accumulation."""
from __future__ import annotations

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from rsl_rl.models import MLPModel
from rsl_rl.utils.logger import Logger

from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_him_runner_cfg
from src.tasks.velocity.rl.go2_reflection import JOINTS, LateralReflection
from src.tasks.velocity.rl.himactor import HIMActor
from src.tasks.velocity.rl.himencoder import HIMEncoder
from src.tasks.velocity.rl.himppo import HIM_PPO
from src.tasks.velocity.rl.himstorage import HIMRolloutStorage
from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner


def _make_obs(
    batch_size: int,
    history: int = 24,
    obs_dim: int = 47,
    target_dim: int = 12,
    aux_state_dim: int = 0,
) -> TensorDict:
    data = {
        "actor": torch.randn(batch_size, history, obs_dim),
        "critic": torch.randn(batch_size, obs_dim + 4),
        "target_encoder": torch.randn(batch_size, target_dim),
        "velocity": torch.randn(batch_size, 3),
    }
    if aux_state_dim > 0:
        data["aux_state"] = torch.randn(batch_size, aux_state_dim)
    return TensorDict(data, batch_size=[batch_size])


def _build_him_pair(
    *,
    num_envs: int,
    num_steps: int,
    history: int = 24,
    obs_dim: int = 47,
    target_dim: int = 12,
    action_dim: int = 12,
    num_mini_batches: int = 2,
    epochs: int = 2,
    grad_accum: int = 1,
    rollout_chunks: int = 1,
    kl_adapt_scope: str = "minibatch",
    mirror_coef: float = 0.0,
    swap_loss_coef: float = 1.0,
    aux_state_dim: int = 0,
    aux_loss_coef: float = 0.0,
    actor_temporal_layernorm: bool = False,
    resume_kl_grace_iters: int = 0,
    desired_kl: float = 0.0155,
    learning_rate: float = 1e-3,
    min_learning_rate: float = 1e-4,
) -> tuple[HIM_PPO, HIMRolloutStorage]:
    sample_obs = _make_obs(
        num_envs, history=history, obs_dim=obs_dim, target_dim=target_dim, aux_state_dim=aux_state_dim
    )
    src_enc = HIMEncoder(
        input_dim=obs_dim,
        history_length=history,
        hidden_dims=(32, 16),
        latent_dim=8,
        velocity_dim=3,
        predict_velocity=True,
        obs_normalization=True,
        decouple_velocity_estimator=True,
        velocity_conv_channels=16,
        velocity_conv_dilations=(1, 2),
        velocity_hidden_dims=(16, 16),
        actor_temporal_channels=8,
        actor_temporal_dim=8,
        actor_temporal_mode="pool6",
        actor_temporal_layernorm=actor_temporal_layernorm,
        aux_state_dim=aux_state_dim,
        aux_hidden_dims=(16, 16),
    )
    tgt_enc = HIMEncoder(
        input_dim=target_dim,
        history_length=1,
        hidden_dims=(32, 16),
        latent_dim=8,
        velocity_dim=3,
        predict_velocity=False,
        obs_normalization=True,
    )
    obs_groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = HIMActor(
        obs=sample_obs,
        obs_groups=obs_groups,
        obs_set="actor",
        output_dim=action_dim,
        source_encoder=src_enc,
        source_obs_group="actor",
        hidden_dims=(32, 16),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
    )
    critic = MLPModel(
        obs=sample_obs,
        obs_groups=obs_groups,
        obs_set="critic",
        output_dim=1,
        hidden_dims=(32, 16),
        activation="elu",
        obs_normalization=True,
    )
    storage = HIMRolloutStorage(
        "rl",
        num_envs,
        num_steps,
        sample_obs,
        [action_dim],
        target_obs_group="target_encoder",
        velocity_obs_group="velocity",
        device="cpu",
        rollout_chunks=rollout_chunks,
    )
    reflection = None
    if mirror_coef > 0.0:
        joint_names = tuple(sorted(JOINTS))
        reflection = LateralReflection(
            joint_names=joint_names,
            action_names=joint_names,
            device="cpu",
            negate_phase=False,
        )
    alg = HIM_PPO(
        source_encoder=src_enc,
        target_encoder=tgt_enc,
        actor=actor,
        critic=critic,
        storage=storage,
        num_learning_epochs=epochs,
        num_mini_batches=num_mini_batches,
        learning_rate=learning_rate,
        min_learning_rate=min_learning_rate,
        encoder_learning_rate=8e-4,
        desired_kl=desired_kl,
        kl_adapt_scope=kl_adapt_scope,
        rollout_chunks=rollout_chunks,
        gradient_accumulation_steps=grad_accum,
        swap_loss_coef=swap_loss_coef,
        actor_mirror_loss_coef=mirror_coef,
        actor_reflection=reflection,
        aux_obs_group="aux_state" if aux_state_dim > 0 else None,
        aux_loss_coef=aux_loss_coef,
        resume_kl_grace_iters=resume_kl_grace_iters,
        device="cpu",
    )
    return alg, storage


def _populate_identical_rollout(alg: HIM_PPO, steps_obs: list[TensorDict], dones_list: list[torch.Tensor], rewards_list: list[torch.Tensor], last_obs: TensorDict) -> None:
    for step_idx, obs_td in enumerate(steps_obs):
        alg.act(obs_td)
        alg.process_env_step(
            obs_td,
            rewards_list[step_idx],
            dones_list[step_idx],
            {},
        )
    alg.compute_returns(last_obs)


@pytest.mark.parametrize("kl_scope", ["minibatch", "iteration"])
@pytest.mark.parametrize("mirror_coef", [0.0, 0.05])
def test_grad_accum_matches_full_batch_ppo_and_encoder_weights(
    kl_scope: str, mirror_coef: float
) -> None:
    # Linear sample-mean objectives (PPO + mirror + velocity estimation with uniform
    # valid masks) match exact full-batch optimizer updates to <= 1e-5 across epochs.
    torch.manual_seed(1234)
    alg_ref, _ = _build_him_pair(
        num_envs=4,
        num_steps=4,
        num_mini_batches=2,
        epochs=2,
        grad_accum=1,
        kl_adapt_scope=kl_scope,
        mirror_coef=mirror_coef,
        swap_loss_coef=0.0,
    )
    torch.manual_seed(1234)
    alg_acc, _ = _build_him_pair(
        num_envs=4,
        num_steps=4,
        num_mini_batches=2,
        epochs=2,
        grad_accum=2,
        kl_adapt_scope=kl_scope,
        mirror_coef=mirror_coef,
        swap_loss_coef=0.0,
    )

    steps_obs = [_make_obs(4) for _ in range(4)]
    dones_list = [torch.zeros(4, dtype=torch.bool) for _ in range(4)]
    rewards_list = [torch.randn(4) for _ in range(4)]
    last_obs = _make_obs(4)

    torch.manual_seed(555)
    _populate_identical_rollout(alg_ref, steps_obs, dones_list, rewards_list, last_obs)
    torch.manual_seed(555)
    _populate_identical_rollout(alg_acc, steps_obs, dones_list, rewards_list, last_obs)

    torch.manual_seed(999)
    losses_ref = alg_ref.update()
    torch.manual_seed(999)
    losses_acc = alg_acc.update()

    assert alg_acc.learning_rate == pytest.approx(alg_ref.learning_rate, rel=1e-5, abs=1e-6)
    for k, v in losses_ref.items():
        if k == "swap":
            # Sinkhorn normalizes across each microbatch even when swap_loss_coef=0.0
            assert losses_acc[k] == pytest.approx(v, rel=1e-2, abs=1e-3), f"Mismatch for {k}"
        else:
            assert losses_acc[k] == pytest.approx(v, rel=1e-4, abs=1e-5), f"Mismatch for {k}"

    for (n1, p1), (n2, p2) in zip(
        alg_ref.actor.state_dict().items(), alg_acc.actor.state_dict().items(), strict=True
    ):
        assert n1 == n2
        torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)

    for p1, p2 in zip(alg_ref.critic.parameters(), alg_acc.critic.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)

    for p1, p2 in zip(alg_ref.target_encoder.parameters(), alg_acc.target_encoder.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)

    torch.testing.assert_close(alg_ref.prototypes, alg_acc.prototypes, atol=1e-5, rtol=1e-5)


def test_grad_accum_with_sinkhorn_swap_and_ppo_step_parity() -> None:
    # With Sinkhorn swap_loss_coef=1.0 on a single logical minibatch step, PPO actor/critic
    # updates still match to 1e-5 and Sinkhorn prototype/encoder weights match closely.
    torch.manual_seed(1234)
    alg_ref, _ = _build_him_pair(
        num_envs=4, num_steps=4, num_mini_batches=1, epochs=1, grad_accum=1, kl_adapt_scope="iteration"
    )
    torch.manual_seed(1234)
    alg_acc, _ = _build_him_pair(
        num_envs=4, num_steps=4, num_mini_batches=1, epochs=1, grad_accum=2, kl_adapt_scope="iteration"
    )
    steps_obs = [_make_obs(4) for _ in range(4)]
    dones_list = [torch.zeros(4, dtype=torch.bool) for _ in range(4)]
    rewards_list = [torch.randn(4) for _ in range(4)]
    last_obs = _make_obs(4)

    torch.manual_seed(555)
    _populate_identical_rollout(alg_ref, steps_obs, dones_list, rewards_list, last_obs)
    torch.manual_seed(555)
    _populate_identical_rollout(alg_acc, steps_obs, dones_list, rewards_list, last_obs)

    torch.manual_seed(999)
    losses_ref = alg_ref.update()
    torch.manual_seed(999)
    losses_acc = alg_acc.update()

    assert losses_acc["surrogate"] == pytest.approx(losses_ref["surrogate"], abs=1e-5)
    assert losses_acc["value"] == pytest.approx(losses_ref["value"], abs=1e-5)
    assert losses_acc["estimation"] == pytest.approx(losses_ref["estimation"], abs=1e-5)
    assert losses_acc["swap"] == pytest.approx(losses_ref["swap"], rel=1e-2)
    for p1, p2 in zip(alg_ref.actor.mlp.parameters(), alg_acc.actor.mlp.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)
    for p1, p2 in zip(alg_ref.critic.parameters(), alg_acc.critic.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)


def test_accumulate_encoder_grads_handles_all_done_microbatch() -> None:
    torch.manual_seed(77)
    alg, _ = _build_him_pair(
        num_envs=4, num_steps=4, num_mini_batches=2, epochs=1, grad_accum=2
    )
    obs = _make_obs(4)
    all_done = torch.ones(4, dtype=torch.bool)
    for _ in range(4):
        alg.act(obs)
        alg.process_env_step(obs, torch.zeros(4), all_done, {})
    alg.compute_returns(obs)
    losses = alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())


def test_multi_chunk_storage_cpu_staging_global_advantages_and_update() -> None:
    torch.manual_seed(42)
    alg, storage = _build_him_pair(
        num_envs=4,
        num_steps=3,
        num_mini_batches=2,
        epochs=2,
        grad_accum=3,
        rollout_chunks=4,
        kl_adapt_scope="iteration",
    )
    assert storage.total_samples == 48

    obs = _make_obs(4)
    for chunk in range(4):
        for step in range(3):
            alg.act(obs)
            next_obs = _make_obs(4)
            dones = torch.zeros(4, dtype=torch.bool)
            rewards = torch.randn(4) + chunk * 0.5 + step * 0.1
            alg.process_env_step(next_obs, rewards, dones, {})
            obs = next_obs
        alg.compute_returns(obs, normalize_advantages=False)
        alg.commit_rollout_chunk()

    alg.finalize_rollout_chunks()
    assert abs(float(storage._cpu_advantages.mean())) < 1e-5
    assert abs(float(storage._cpu_advantages.std()) - 1.0) < 1e-4

    batches = list(
        storage.mini_batch_generator(num_mini_batches=2, num_epochs=2, gradient_accumulation_steps=3)
    )
    assert len(batches) == 12
    assert all(b.observations.batch_size[0] == 8 for b in batches)

    losses = alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
    assert alg.completed_learning_iterations == 1

    saved = alg.save()
    assert saved["completed_learning_iterations"] == 1
    alg2, _ = _build_him_pair(
        num_envs=4,
        num_steps=3,
        num_mini_batches=2,
        epochs=2,
        grad_accum=3,
        rollout_chunks=4,
        kl_adapt_scope="iteration",
    )
    alg2.load(saved, None, strict=True)
    assert alg2.completed_learning_iterations == 1


def test_velocity_runner_multi_chunk_logger_preserves_cfg_and_agile_pause(tmp_path) -> None:
    class _DummyEnv:
        num_envs = 4
        num_actions = 6
        max_episode_length = 10
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
            self.unwrapped = SimpleNamespace(
                cfg=SimpleNamespace(
                    sim=SimpleNamespace(nan_guard=SimpleNamespace(enabled=False)),
                    episode_length_s=20.0,
                )
            )
            self.cfg = self.unwrapped.cfg

        def get_observations(self) -> TensorDict:
            return _make_obs(self.num_envs, history=24, obs_dim=47, target_dim=12)

        def step(self, actions: torch.Tensor):
            return (
                _make_obs(self.num_envs, history=24, obs_dim=47, target_dim=12),
                torch.ones(self.num_envs),
                torch.zeros(self.num_envs, dtype=torch.bool),
                {"episode": {}},
            )

        def reset(self):
            return self.get_observations(), {}

    cfg = unitree_go2_him_runner_cfg()
    cfg_dict = {
        "seed": 42,
        "num_steps_per_env": 3,
        "save_interval": 1,
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "clip_actions": 100.0,
        "logger": "tensorboard",
        "experiment_name": "test_vbatch",
        "run_name": "test_run",
        "check_for_nan": True,
        "actor": {
            "class_name": "src.tasks.velocity.rl.himactor:HIMActor",
            "hidden_dims": (32, 16),
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        },
        "critic": {
            "class_name": "rsl_rl.models:MLPModel",
            "hidden_dims": (32, 16),
            "activation": "elu",
            "obs_normalization": True,
        },
        "algorithm": {
            "class_name": "src.tasks.velocity.rl.himppo:HIM_PPO",
            "num_learning_epochs": 1,
            "num_mini_batches": 2,
            "rollout_chunks": 2,
            "gradient_accumulation_steps": 2,
            "learning_rate": 1e-3,
            "kl_adapt_scope": "iteration",
            "source_encoder": {
                "class_name": "src.tasks.velocity.rl.himencoder:HIMEncoder",
                "hidden_dims": (32, 16),
                "latent_dim": 8,
                "velocity_dim": 3,
                "predict_velocity": True,
                "obs_normalization": True,
            },
            "target_encoder": {
                "class_name": "src.tasks.velocity.rl.himencoder:HIMEncoder",
                "hidden_dims": (32, 16),
                "latent_dim": 8,
                "velocity_dim": 3,
                "predict_velocity": False,
                "obs_normalization": True,
            },
            "rnd_cfg": None,
        },
    }
    del cfg

    env = _DummyEnv()
    log_dir = tmp_path / "run_seg1"
    log_dir.mkdir()
    runner = VelocityOnPolicyRunner.__new__(VelocityOnPolicyRunner)
    runner.env = env
    runner.cfg = cfg_dict
    runner.device = "cpu"
    runner.is_distributed = False
    runner.gpu_global_rank = 0
    runner.current_learning_iteration = 0
    runner.alg = HIM_PPO.construct_algorithm(env.get_observations(), env, deepcopy(cfg_dict), "cpu")
    runner.logger = Logger(
        log_dir=str(log_dir),
        cfg=cfg_dict,
        env_cfg=env.cfg,
        num_envs=env.num_envs,
        is_distributed=False,
        gpu_world_size=1,
        gpu_global_rank=0,
        device="cpu",
    )
    runner.export_policy_to_onnx = lambda *_a, **_kw: None

    # Pre-create pause file before learn triggers after first iteration cleanly via hook
    pause_file = tmp_path / "PAUSE_REQUESTED"
    pause_state_file = tmp_path / "pause_state.json"
    runner.configure_agile_pause(
        pause_file=pause_file,
        pause_state_file=pause_state_file,
        target_total_iterations=3,
        install_signals=False,
    )
    orig_save = runner.save
    def _save_and_request_pause(path, infos=None):
        torch.save(
            {
                "model_state_dict": runner.alg.actor.state_dict(),
                "completed_learning_iterations": runner.alg.completed_learning_iterations,
                "iter": runner.current_learning_iteration,
            },
            path,
        )
        if runner.current_learning_iteration == 1:
            pause_file.write_text("{}\n")
    runner.save = _save_and_request_pause
    del orig_save

    runner.learn(3)
    assert runner.cfg["num_steps_per_env"] == 3
    assert runner.logger.tot_timesteps == 2 * (2 * 3 * 4)
    import json as _json
    st = _json.loads(pause_state_file.read_text(encoding="utf-8"))
    assert st["status"] == "paused"
    assert st["completed_updates"] == 2
    assert st["remaining_iterations"] == 1


def test_resume_kl_grace_window_preserves_lr_then_resumes_adaptation() -> None:
    torch.manual_seed(701)
    alg, _ = _build_him_pair(
        num_envs=4,
        num_steps=4,
        num_mini_batches=2,
        epochs=1,
        grad_accum=1,
        kl_adapt_scope="iteration",
        resume_kl_grace_iters=3,
        desired_kl=1e-4,
        learning_rate=5e-4,
        min_learning_rate=1e-4,
    )
    saved = alg.save()
    load_cfg = {
        "actor": True,
        "critic": True,
        "target_encoder": True,
        "prototypes": True,
        "optimizer": True,
        "encoder_optimizer": True,
        "iteration": False,
    }
    alg.load(saved, load_cfg, strict=True)
    assert alg._kl_grace_remaining == 3

    for remaining_expected in (2, 1, 0):
        steps_obs = [_make_obs(4) for _ in range(4)]
        dones_list = [torch.zeros(4, dtype=torch.bool) for _ in range(4)]
        rewards_list = [torch.ones(4) for _ in range(4)]
        last_obs = _make_obs(4)
        _populate_identical_rollout(alg, steps_obs, dones_list, rewards_list, last_obs)
        # Force an extreme KL inside the grace window; LR must stay frozen.
        alg._adapt_ppo_learning_rate(torch.tensor(0.5))
        assert alg.learning_rate == pytest.approx(5e-4)
        alg.update()
        assert alg._kl_grace_remaining == remaining_expected
        assert alg.learning_rate == pytest.approx(5e-4)
        assert alg.ppo_optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)

    # Once the grace window has elapsed, high KL adapts LR normally.
    alg._adapt_ppo_learning_rate(torch.tensor(0.5))
    assert alg.learning_rate < 5e-4
    assert alg.ppo_optimizer.param_groups[0]["lr"] == pytest.approx(alg.learning_rate)


def test_aux_state_grad_accum_and_rollout_chunks_parity() -> None:
    torch.manual_seed(702)
    alg_ref, _ = _build_him_pair(
        num_envs=4,
        num_steps=4,
        num_mini_batches=2,
        epochs=2,
        grad_accum=1,
        kl_adapt_scope="iteration",
        swap_loss_coef=0.0,
        aux_state_dim=16,
        aux_loss_coef=2.0,
        actor_temporal_layernorm=True,
    )
    torch.manual_seed(702)
    alg_acc, _ = _build_him_pair(
        num_envs=4,
        num_steps=4,
        num_mini_batches=2,
        epochs=2,
        grad_accum=2,
        kl_adapt_scope="iteration",
        swap_loss_coef=0.0,
        aux_state_dim=16,
        aux_loss_coef=2.0,
        actor_temporal_layernorm=True,
    )
    torch.manual_seed(703)
    steps_obs = [_make_obs(4, aux_state_dim=16) for _ in range(4)]
    dones_list = [torch.zeros(4, dtype=torch.bool) for _ in range(4)]
    rewards_list = [torch.randn(4) for _ in range(4)]
    last_obs = _make_obs(4, aux_state_dim=16)

    torch.manual_seed(704)
    _populate_identical_rollout(alg_ref, steps_obs, dones_list, rewards_list, last_obs)
    torch.manual_seed(704)
    _populate_identical_rollout(alg_acc, steps_obs, dones_list, rewards_list, last_obs)

    torch.manual_seed(705)
    loss_ref = alg_ref.update()
    torch.manual_seed(705)
    loss_acc = alg_acc.update()

    assert "aux_state" in loss_ref and torch.isfinite(torch.tensor(loss_ref["aux_state"]))
    assert loss_ref["aux_state"] == pytest.approx(loss_acc["aux_state"], abs=1e-5)
    for p_ref, p_acc in zip(alg_ref.actor.parameters(), alg_acc.actor.parameters(), strict=True):
        torch.testing.assert_close(p_ref, p_acc, atol=1e-5, rtol=1e-5)

    # Also exercise multi-chunk CPU staging (rollout_chunks=2) with aux_state in storage.
    alg_chunk, storage_chunk = _build_him_pair(
        num_envs=4,
        num_steps=2,
        num_mini_batches=1,
        epochs=1,
        grad_accum=2,
        rollout_chunks=2,
        kl_adapt_scope="iteration",
        aux_state_dim=16,
        aux_loss_coef=2.0,
        actor_temporal_layernorm=True,
    )
    for chunk_idx in range(2):
        c_obs = [_make_obs(4, aux_state_dim=16) for _ in range(2)]
        c_dones = [torch.zeros(4, dtype=torch.bool) for _ in range(2)]
        c_rew = [torch.randn(4) for _ in range(2)]
        _populate_identical_rollout(alg_chunk, c_obs, c_dones, c_rew, _make_obs(4, aux_state_dim=16))
        alg_chunk.commit_rollout_chunk()
        assert storage_chunk._committed_chunks == chunk_idx + 1
    alg_chunk.finalize_rollout_chunks()
    chunk_losses = alg_chunk.update()
    assert "aux_state" in chunk_losses and torch.isfinite(torch.tensor(chunk_losses["aux_state"]))


def test_aux_state_and_temporal_layernorm_export_parity_and_legacy_keys() -> None:
    prepare = pytest.importorskip("sim2sim.prepare")
    _build_scriptable_export = prepare._build_scriptable_export

    torch.manual_seed(706)
    obs = _make_obs(3, history=24, obs_dim=47, target_dim=12, aux_state_dim=16)
    enc = HIMEncoder(
        input_dim=47,
        history_length=24,
        hidden_dims=(64, 32),
        latent_dim=16,
        velocity_dim=3,
        predict_velocity=True,
        obs_normalization=True,
        decouple_velocity_estimator=True,
        velocity_conv_channels=32,
        velocity_conv_dilations=(1, 2, 4),
        velocity_hidden_dims=(32, 16),
        actor_temporal_channels=16,
        actor_temporal_dim=8,
        actor_temporal_mode="pool6",
        actor_temporal_layernorm=True,
        aux_state_dim=16,
        aux_hidden_dims=(32, 16),
    )
    assert enc.aux_state_norm.elementwise_affine is False
    actor = HIMActor(
        obs=obs,
        obs_groups={"actor": ["actor"]},
        obs_set="actor",
        output_dim=12,
        source_encoder=enc,
        source_obs_group="actor",
        hidden_dims=(32, 16),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"},
    )
    assert isinstance(actor.temporal_mlp[-1], torch.nn.LayerNorm)
    actor.eval()
    actor.obs_normalizer.eval()
    enc.obs_normalizer.eval()
    enc.velocity_obs_normalizer.eval()

    jit_wrap = actor.as_jit().eval()
    scriptable = _build_scriptable_export(actor).eval()
    scripted = torch.jit.script(scriptable)

    with torch.no_grad():
        ref = actor(obs).detach()
        out_jit = jit_wrap(obs["actor"])
        out_scriptable = scriptable(obs["actor"])
        out_ts = scripted(obs["actor"])
    torch.testing.assert_close(out_jit, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_scriptable, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_ts, ref, atol=1e-5, rtol=1e-5)

    # Legacy mode (aux_state_dim=0, actor_temporal_layernorm=False) keeps zero extra keys.
    legacy_enc = HIMEncoder(
        input_dim=47,
        history_length=24,
        hidden_dims=(64, 32),
        latent_dim=16,
        velocity_dim=3,
        predict_velocity=True,
        decouple_velocity_estimator=True,
        velocity_conv_channels=32,
        velocity_conv_dilations=(1, 2, 4),
        velocity_hidden_dims=(32, 16),
        actor_temporal_channels=16,
        actor_temporal_dim=8,
        actor_temporal_mode="pool6",
    )
    assert not hasattr(legacy_enc, "aux_state_mlp")
    assert not any("aux_state" in k for k in legacy_enc.state_dict())
    legacy_actor = HIMActor(
        obs=obs,
        obs_groups={"actor": ["actor"]},
        obs_set="actor",
        output_dim=12,
        source_encoder=legacy_enc,
        source_obs_group="actor",
        hidden_dims=(32, 16),
        activation="elu",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"},
    )
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in legacy_actor.temporal_mlp)
    legacy_actor.eval()
    legacy_scripted = torch.jit.script(_build_scriptable_export(legacy_actor).eval())
    with torch.no_grad():
        torch.testing.assert_close(legacy_scripted(obs["actor"]), legacy_actor(obs).detach(), atol=1e-5, rtol=1e-5)
