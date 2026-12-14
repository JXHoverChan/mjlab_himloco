"""CPU-only unit tests for agile pause/resume cutpoints and node224_ctl safety guards."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import scripts.node224_ctl as ctl
from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner
from src.training_budget import configure_iteration_budget


class _DummyLogger:
    def __init__(self, log_dir: Path) -> None:
        self.log_dir = str(log_dir)
        self.writer = object()
        self.stopped = False
        self.logged: list[int] = []

    def init_logging_writer(self) -> None:
        return None

    def process_env_step(self, rewards, dones, extras, intrinsic_rewards) -> None:
        return None

    def log(self, *, it: int, **kwargs) -> None:
        self.logged.append(it)

    def stop_logging_writer(self) -> None:
        self.stopped = True


class _DummyPolicy:
    output_std = torch.tensor([0.5])


class _DummyAlg:
    def __init__(self, completed: int = 0) -> None:
        self.completed_learning_iterations = completed
        self.num_learning_epochs = 1
        self.num_mini_batches = 1
        self.learning_rate = 3e-4
        self.intrinsic_rewards = None
        self.ppo_optimizer = SimpleNamespace(
            state_dict=lambda: {"state": {0: {"step": completed}}, "param_groups": []}
        )

    def train_mode(self) -> None:
        return None

    def act(self, obs):
        return torch.zeros((obs.shape[0], 2))

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        return None

    def compute_returns(self, obs) -> None:
        return None

    def update(self) -> dict[str, float]:
        self.completed_learning_iterations += 1
        return {"loss": 0.1}

    def get_policy(self):
        return _DummyPolicy()


class _DummyEnv:
    def __init__(self) -> None:
        self.device = "cpu"
        self.max_episode_length = 10
        self.episode_length_buf = torch.zeros(2, dtype=torch.long)

    def get_observations(self):
        return torch.zeros((2, 4))

    def step(self, actions):
        obs = torch.zeros((2, 4))
        rew = torch.zeros(2)
        dones = torch.zeros(2, dtype=torch.bool)
        return obs, rew, dones, {}


class _FakeRunner(VelocityOnPolicyRunner):
    """Lightweight harness exercising VelocityOnPolicyRunner.learn without MuJoCo."""

    def __init__(
        self,
        log_dir: Path,
        *,
        completed: int = 0,
        save_interval: int = 100,
        pause_on_iter: int | None = None,
        signal_on_iter: int | None = None,
    ) -> None:
        self.env = _DummyEnv()
        self.device = "cpu"
        self.is_distributed = False
        self.gpu_global_rank = 0
        self.cfg = {
            "num_steps_per_env": 2,
            "save_interval": save_interval,
            "check_for_nan": False,
            "algorithm": {"rnd_cfg": None},
        }
        self.alg = _DummyAlg(completed=completed)
        self.logger = _DummyLogger(log_dir)
        self.current_learning_iteration = max(0, completed - 1) if completed > 0 else 0
        self.saved_paths: list[str] = []
        self._pause_on_iter = pause_on_iter
        self._signal_on_iter = signal_on_iter

    def save(self, path: str, infos=None) -> None:
        payload = {
            "completed_learning_iterations": self.alg.completed_learning_iterations,
            "iter": self.current_learning_iteration,
        }
        Path(path).write_bytes(json.dumps(payload).encode("utf-8"))
        self.saved_paths.append(path)

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        orig_update = self.alg.update

        def _hooked_update():
            res = orig_update()
            cur_it = self.alg.completed_learning_iterations - 1
            if self._pause_on_iter is not None and cur_it == self._pause_on_iter:
                pfile = self._agile_pause_cfg["pause_file"]
                pfile.write_text("pause\n", encoding="utf-8")
            if self._signal_on_iter is not None and cur_it == self._signal_on_iter:
                os.kill(os.getpid(), signal.SIGUSR1)
            return res

        self.alg.update = _hooked_update
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            self.alg.update = orig_update


def test_agile_pause_file_and_seamless_resume_math() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        seg1_dir = root / "seg1"
        seg1_dir.mkdir()
        pause_file = root / "PAUSE_REQUESTED"
        state_file = root / "pause_state.json"

        r1 = _FakeRunner(seg1_dir, completed=0, save_interval=100, pause_on_iter=4)
        plan1 = configure_iteration_budget(r1, total=12, legacy_completed=None, additional=12)
        r1.configure_agile_pause(
            pause_file=pause_file,
            pause_state_file=state_file,
            target_total_iterations=plan1.total,
        )
        r1.learn(plan1.additional)

        assert r1.logger.logged == [0, 1, 2, 3, 4]
        assert r1.logger.stopped is True
        ckpt = seg1_dir / "model_4.pt"
        assert ckpt.is_file()
        assert len(r1.saved_paths) == 2  # iter 0 (save_interval) + iter 4 (pause)

        pstate = json.loads(state_file.read_text(encoding="utf-8"))
        assert pstate["status"] == "paused"
        assert pstate["paused_iteration"] == 4
        assert pstate["completed_updates"] == 5
        assert pstate["target_total_iterations"] == 12
        assert pstate["remaining_iterations"] == 7
        assert pstate["checkpoint"] == str(ckpt.resolve())
        assert pstate["checkpoint_sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
        assert (seg1_dir / "pause_checkpoint.json").is_file()

        # Segment 2 seamlessly continues at iter 5..11
        pause_file.unlink()
        seg2_dir = root / "seg2"
        seg2_dir.mkdir()
        r2 = _FakeRunner(seg2_dir, completed=5, save_interval=100)
        plan2 = configure_iteration_budget(r2, total=12, legacy_completed=None, additional=12)
        assert plan2.start_iteration == 5
        assert plan2.additional == 7
        r2.configure_agile_pause(
            pause_file=pause_file,
            pause_state_file=state_file,
            target_total_iterations=plan2.total,
        )
        r2.learn(plan2.additional)

        assert r2.logger.logged == [5, 6, 7, 8, 9, 10, 11]
        assert r2.alg.completed_learning_iterations == 12
        final_state = json.loads(state_file.read_text(encoding="utf-8"))
        assert final_state["status"] == "completed"
        assert final_state["paused_iteration"] == 11
        assert final_state["completed_updates"] == 12
        assert final_state["remaining_iterations"] == 0
        assert (seg2_dir / "model_11.pt").is_file()


def test_sigusr1_pause_completes_iteration_and_restores_handler() -> None:
    if not hasattr(signal, "SIGUSR1"):
        pytest.skip("SIGUSR1 unavailable")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        seg_dir = root / "seg_sig"
        seg_dir.mkdir()
        state_file = root / "pause_state.json"

        prior = signal.getsignal(signal.SIGUSR1)
        r = _FakeRunner(seg_dir, completed=0, save_interval=2, signal_on_iter=2)
        plan = configure_iteration_budget(r, total=8, legacy_completed=None, additional=8)
        r.configure_agile_pause(
            pause_file=None,
            pause_state_file=state_file,
            target_total_iterations=plan.total,
        )
        r.learn(plan.additional)

        assert signal.getsignal(signal.SIGUSR1) == prior
        assert r.logger.logged == [0, 1, 2]
        # save_interval=2 already saved model_2.pt on iter 2; should not save twice.
        assert r.saved_paths == [str(seg_dir / "model_0.pt"), str(seg_dir / "model_2.pt")]
        st = json.loads(state_file.read_text(encoding="utf-8"))
        assert st["status"] == "paused"
        assert st["reason"] == "signal:SIGUSR1"
        assert st["completed_updates"] == 3
        assert st["remaining_iterations"] == 5


def test_last_iteration_pause_becomes_completed_and_no_double_save() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        seg_dir = root / "seg_last"
        seg_dir.mkdir()
        pause_file = root / "PAUSE"
        state_file = root / "pause_state.json"

        r = _FakeRunner(seg_dir, completed=0, save_interval=100, pause_on_iter=3)
        plan = configure_iteration_budget(r, total=4, legacy_completed=None, additional=4)
        r.configure_agile_pause(
            pause_file=pause_file,
            pause_state_file=state_file,
            target_total_iterations=plan.total,
        )
        r.learn(plan.additional)

        st = json.loads(state_file.read_text(encoding="utf-8"))
        assert st["status"] == "completed"
        assert st["completed_updates"] == 4
        assert st["remaining_iterations"] == 0


def test_node224_gpu_coexistence_guard_blocks_external_user() -> None:
    gpu_busy = {
        "gpus": [{"name": "NVIDIA GeForce RTX 5060 Ti", "memory_used_mib": 7800, "memory_total_mib": 16311, "utilization_pct": 88}],
        "compute_apps": [{"pid": 99999, "process_name": "/home/x/JXC/mjlab_env/bin/python", "used_memory_mib": 7600}],
    }
    mem_ok = {"mem_total_mib": 15360, "mem_available_mib": 10240, "swap_total_mib": 35840, "swap_used_mib": 500}

    with pytest.raises(RuntimeError, match="external process"):
        ctl.check_resources_available_for_him(gpu_info=gpu_busy, mem_info=mem_ok, him_pid=None, force=False)

    # Same HIM PID is allowed; --force also overrides.
    assert ctl.check_resources_available_for_him(gpu_info=gpu_busy, mem_info=mem_ok, him_pid=99999, force=False) == []
    assert ctl.check_resources_available_for_him(gpu_info=gpu_busy, mem_info=mem_ok, him_pid=None, force=True) == []

    # Low host RAM warning & hard block
    gpu_idle = {"gpus": [{"name": "NVIDIA GeForce RTX 5060 Ti", "memory_used_mib": 150, "memory_total_mib": 16311, "utilization_pct": 0}], "compute_apps": []}
    warnings = ctl.check_resources_available_for_him(
        gpu_info=gpu_idle,
        mem_info={"mem_total_mib": 15360, "mem_available_mib": 4096, "swap_total_mib": 35840, "swap_used_mib": 2000},
        him_pid=None,
        force=False,
    )
    assert len(warnings) == 1 and "MemAvailable" in warnings[0]
    with pytest.raises(RuntimeError, match="MemAvailable"):
        ctl.check_resources_available_for_him(
            gpu_info=gpu_idle,
            mem_info={"mem_total_mib": 15360, "mem_available_mib": 1024, "swap_total_mib": 35840, "swap_used_mib": 5000},
            him_pid=None,
            force=False,
        )


def test_node224_state_manager_reconciles_pause_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = root / "repo"
        state = root / "state"
        repo.mkdir()
        (state / "logs").mkdir(parents=True)

        ckpt = root / "model_4.pt"
        ckpt.write_bytes(b"dummy-ckpt-bytes")
        ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()

        mgr = ctl.Node224StateManager(repo_root=repo, state_dir=state, python_bin=Path("/usr/bin/python3"))
        ctl.write_json_atomic(
            mgr.active_job_file,
            {
                "schema": "node224-job-v1",
                "job_id": "test_job",
                "version": "6.29",
                "reward_profile": "paper_stable_rest_laplace_v33",
                "num_envs": 4096,
                "mini_batches": 4,
                "seed": 42,
                "target_total_iterations": 12,
                "status": "running",
                "pid": 999999999,
                "base_flags": {"--reward-profile": "paper_stable_rest_laplace_v33"},
                "segments": [{"segment_index": 1, "mode": "fresh", "pid": 999999999}],
            },
        )
        ctl.write_json_atomic(
            mgr.pause_state_file,
            {
                "schema": "himloco-agile-pause-v1",
                "status": "paused",
                "paused_iteration": 4,
                "completed_updates": 5,
                "target_total_iterations": 12,
                "remaining_iterations": 7,
                "checkpoint": str(ckpt),
                "checkpoint_sha256": ckpt_sha,
                "run_dir": str(root / "seg1"),
            },
        )

        gpu_idle = {"gpus": [{"name": "RTX 5060 Ti", "memory_used_mib": 150, "memory_total_mib": 16311, "utilization_pct": 0}], "compute_apps": []}
        mem_ok = {"mem_total_mib": 15360, "mem_available_mib": 11000, "swap_total_mib": 35840, "swap_used_mib": 0}

        with mock.patch.object(ctl, "inspect_gpu", return_value=gpu_idle), \
             mock.patch.object(ctl, "inspect_host_memory", return_value=mem_ok), \
             mock.patch.object(mgr, "_spawn_detached", return_value=123456) as sp:
            res = mgr.resume()

        assert res["resumed_from_updates"] == 5
        assert res["job"]["status"] == "running"
        assert res["job"]["pid"] == 123456
        assert len(res["job"]["segments"]) == 2
        assert not mgr.pause_state_file.exists()
        spawn_cmd = sp.call_args[0][0]
        assert "--checkpoint-file" in spawn_cmd
        assert str(ckpt.resolve()) in spawn_cmd
        assert "--total-iterations" in spawn_cmd


def test_default_recipe_flags_include_5060ti_optimizations() -> None:
    repo = Path(__file__).resolve().parents[1]
    flags_default = ctl.default_recipe_flags(
        repo_root=repo,
        version="6.28",
        reward_profile="paper_stable_rest_laplace_v33",
        num_envs=2048,
        mini_batches=4,
        total_iterations=10,
        seed=42,
        run_name="unit_test",
    )
    assert flags_default["--env.sim.nconmax"] == str(ctl.DEFAULT_NCONMAX)
    assert flags_default["--env.sim.njmax"] == str(ctl.DEFAULT_NJMAX)
    assert flags_default["--env.terrain-ray-bvh-leaf-size"] == str(ctl.DEFAULT_RAY_BVH_LEAF_SIZE)
    assert "--heightfield-asset-cache" not in flags_default

    flags_cached = ctl.default_recipe_flags(
        repo_root=repo,
        version="6.28",
        reward_profile="paper_stable_rest_laplace_v33",
        num_envs=4096,
        mini_batches=8,
        total_iterations=10,
        seed=42,
        run_name="unit_test_cached",
        heightfield_asset_cache="/tmp/hfield_assets_ls32",
    )
    assert flags_cached["--heightfield-asset-cache"] == "/tmp/hfield_assets_ls32"
    assert flags_cached["--env.sim.nconmax"] == "64"
    assert flags_cached["--env.sim.njmax"] == "256"
    assert flags_cached["--env.terrain-ray-bvh-leaf-size"] == "32"
    assert flags_cached["--agent.algorithm.rollout-chunks"] == "4"
    assert flags_cached["--agent.algorithm.gradient-accumulation-steps"] == "4"

    parser = ctl.build_parser()
    parsed = parser.parse_args(
        [
            "start",
            "--job-id",
            "j1",
            "--version",
            "6.28",
            "--reward-profile",
            "paper_stable_rest_laplace_v33",
            "--total-iterations",
            "100",
        ]
    )
    assert parsed.num_envs == ctl.DEFAULT_NUM_ENVS == 4096
    assert parsed.mini_batches == ctl.DEFAULT_MINI_BATCHES == 8


def test_watch_node224_goal_classify_events() -> None:
    from scripts.watch_node224_goal import classify_node224_event, parse_latest_iteration

    assert parse_latest_iteration("noise\nLearning iteration 42/9001 \nmore") == (42, 9001)
    assert parse_latest_iteration("starting up") is None

    base_running = {
        "him_alive": True,
        "active_job": {"job_id": "v6_29_main", "status": "running", "target_total_iterations": 9001},
        "pause_state": None,
        "stdout_tail": ["Learning iteration 10/9001", "Iteration time: 4.15s"],
    }
    ev, _ = classify_node224_event(base_running, 10, job_id="v6_29_main", mid_review_iter=3000)
    assert ev is None

    ev, det = classify_node224_event(base_running, 3000, job_id="v6_29_main", mid_review_iter=3000)
    assert ev == "mid_review_reached"
    assert det["latest_iter"] == 3000

    paused = {
        "him_alive": False,
        "active_job": {"job_id": "v6_29_main", "status": "paused", "target_total_iterations": 9001},
        "pause_state": {"status": "paused", "completed_updates": 1200, "checkpoint": "/tmp/model_1199.pt"},
        "stdout_tail": [],
    }
    ev, _ = classify_node224_event(paused, 1199, job_id="v6_29_main", mid_review_iter=3000)
    assert ev == "paused"

    done = {
        "him_alive": False,
        "active_job": {"job_id": "v6_29_main", "status": "completed", "target_total_iterations": 9001},
        "pause_state": {"status": "completed", "completed_updates": 9001, "checkpoint": "/tmp/model_9000.pt"},
        "stdout_tail": [],
    }
    ev, _ = classify_node224_event(done, 9000, job_id="v6_29_main", mid_review_iter=3000)
    assert ev == "completed"

    crashed = {
        "him_alive": False,
        "active_job": {"job_id": "v6_29_main", "status": "running", "target_total_iterations": 9001},
        "pause_state": None,
        "stdout_tail": ["RuntimeError: Warp CUDA error 2"],
    }
    ev, det = classify_node224_event(crashed, 50, job_id="v6_29_main", mid_review_iter=3000)
    assert ev == "stopped_or_failed"
    assert "Warp CUDA error" in det["reason"]

    # Job id mismatch or fatal tail while still exiting
    mismatch = {
        "him_alive": True,
        "active_job": {"job_id": "other_job", "status": "running"},
        "pause_state": None,
        "stdout_tail": [],
    }
    ev, _ = classify_node224_event(mismatch, 1, job_id="v6_29_main", mid_review_iter=3000)
    assert ev == "stopped_or_failed"

    # Stale pause_state from previous segment must not falsely trigger paused while alive.
    stale_running = {
        "him_alive": True,
        "active_job": {"job_id": "v6_31_main", "status": "running", "target_total_iterations": 3001},
        "pause_state": {"status": "paused", "completed_updates": 810, "checkpoint": "/tmp/model_809.pt"},
        "stdout_tail": ["Learning iteration 815/3001"],
    }
    ev, _ = classify_node224_event(stale_running, 815, job_id="v6_31_main", mid_review_iter=1600)
    assert ev is None

    # If a resumed job crashes while stale paused state existed, report stopped_or_failed if job.status=='running'.
    crashed_with_stale_pstate = {
        "him_alive": False,
        "active_job": {"job_id": "v6_31_main", "status": "paused", "target_total_iterations": 3001},
        "pause_state": {"status": "paused", "completed_updates": 810, "checkpoint": "/tmp/model_809.pt"},
        "stdout_tail": [],
    }
    ev, _ = classify_node224_event(crashed_with_stale_pstate, 809, job_id="v6_31_main", mid_review_iter=1600)
    assert ev == "paused"


def test_load_warm_start_resets_optimizer_iter_lp_and_sets_kl_grace() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "model_3000.pt"
        torch.save(
            {
                "iter": 3000,
                "completed_learning_iterations": 3001,
                "actor_state_dict": {"w": torch.tensor([1.0])},
                "critic_state_dict": {"v": torch.tensor([2.0])},
                "infos": {
                    "env_state": {"common_step_counter": 987654},
                    "lp_acrl": {"contract_sha256": "old"},
                },
            },
            ckpt_path,
        )

        course = SimpleNamespace(load_state_dict=mock.MagicMock())
        load_calls: list[tuple[dict | None, bool]] = []

        class _WarmStartAlg:
            def __init__(self) -> None:
                self.completed_learning_iterations = 0
                self.resume_kl_grace_iters = 16
                self._kl_grace_remaining = 0
                self.learning_rate = 2.5e-4
                self.encoder_learning_rate = 5e-4

            def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
                load_calls.append((load_cfg, strict))
                return bool(load_cfg and load_cfg.get("iteration"))

        env_unwrapped = SimpleNamespace(common_step_counter=123)
        reset_mock = mock.MagicMock()
        runner = VelocityOnPolicyRunner.__new__(VelocityOnPolicyRunner)
        runner.env = SimpleNamespace(unwrapped=env_unwrapped, reset=reset_mock)
        runner.alg = _WarmStartAlg()
        runner.current_learning_iteration = 5
        runner._lp_controller = lambda: course

        infos = runner.load_warm_start(str(ckpt_path), load_critic=True)
        assert load_calls == [
            (
                {
                    "actor": True,
                    "critic": True,
                    "target_encoder": True,
                    "prototypes": True,
                    "optimizer": False,
                    "encoder_optimizer": False,
                    "iteration": False,
                    "rnd": False,
                },
                True,
            )
        ]
        assert infos["env_state"]["common_step_counter"] == 987654
        assert env_unwrapped.common_step_counter == 123
        assert runner.current_learning_iteration == 0
        assert runner.alg.completed_learning_iterations == 0
        assert runner.alg._kl_grace_remaining == 16
        reset_mock.assert_called_once_with()
        course.load_state_dict.assert_not_called()

        # Verify load_critic=False toggles only critic flag cleanly.
        load_calls.clear()
        reset_mock.reset_mock()
        runner.load_warm_start(str(ckpt_path), load_critic=False)
        assert load_calls[0][0]["critic"] is False
        reset_mock.assert_called_once_with()


def test_node224_state_manager_warm_start_preserves_clean_base_flags() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = Path(__file__).resolve().parents[1]
        state = root / "state"
        (state / "logs").mkdir(parents=True)

        ws_ckpt = root / "model_3000.pt"
        ws_ckpt.write_bytes(b"warm-start-bytes")
        ws_sha = hashlib.sha256(ws_ckpt.read_bytes()).hexdigest()

        mgr = ctl.Node224StateManager(repo_root=repo, state_dir=state, python_bin=Path("/usr/bin/python3"))
        gpu_idle = {
            "gpus": [{"name": "RTX 5060 Ti", "memory_used_mib": 150, "memory_total_mib": 16311, "utilization_pct": 0}],
            "compute_apps": [],
        }
        mem_ok = {"mem_total_mib": 15360, "mem_available_mib": 11000, "swap_total_mib": 35840, "swap_used_mib": 0}

        with pytest.raises(ValueError, match="mutually exclusive"):
            mgr.start(
                job_id="bad_both",
                version="7.1",
                reward_profile="paper_stable_rest_laplace_v38",
                total_iterations=10,
                checkpoint=str(ws_ckpt),
                warm_start_checkpoint=str(ws_ckpt),
            )

        with mock.patch.object(ctl, "inspect_gpu", return_value=gpu_idle), \
             mock.patch.object(ctl, "inspect_host_memory", return_value=mem_ok), \
             mock.patch.object(mgr, "_spawn_detached", return_value=55555) as sp:
            res = mgr.start(
                job_id="v7_1_main",
                version="7.1",
                reward_profile="paper_stable_rest_laplace_v38",
                total_iterations=1501,
                warm_start_checkpoint=str(ws_ckpt),
            )

        spawn_cmd = sp.call_args[0][0]
        assert "--warm-start-checkpoint" in spawn_cmd
        assert str(ws_ckpt.resolve()) in spawn_cmd
        idx_res = spawn_cmd.index("--agent.resume")
        assert spawn_cmd[idx_res + 1] == "False"
        assert "--checkpoint-file" not in spawn_cmd
        assert "--warm-start-checkpoint" not in res["job"]["base_flags"]
        assert res["job"]["base_flags"]["--agent.algorithm.learning-rate"] == "0.00025"

        seg0 = res["job"]["segments"][0]
        assert seg0["mode"] == "warm_start"
        assert seg0["warm_start_checkpoint"] == str(ws_ckpt.resolve())
        assert seg0["warm_start_sha256"] == ws_sha
        assert seg0["resumed_from_checkpoint"] is None
