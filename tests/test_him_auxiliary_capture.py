"""CPU-only contract tests; these fixtures are not physical-rollout evidence."""
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import json

import pytest
import torch

from test_him_auxiliary_audit import fixture  # shared synthetic production learner
from src.experiment_control.him_auxiliary_audit import _same


def test_first_batch_uses_production_kl_schedule_then_stops_before_any_optimizer_step(tmp_path, fixture):
    from src.experiment_control.him_auxiliary_capture import capture_next_runner_auxiliary
    alg, _, cfg, context = fixture
    alg.schedule = cfg['algorithm']['schedule'] = 'adaptive'
    # Deterministically put the old distribution far from the current policy.
    alg.storage.distribution_params[0].add_(2.)
    before = deepcopy(alg.save())
    old_lr = alg.learning_rate
    calls = []
    def learn(num_learning_iterations, init_at_random_ep_len):
        calls.append((num_learning_iterations, init_at_random_ep_len))
        alg.update()  # unchanged production update, including KL and LR sync
        pytest.fail('Diagnostic capture must not return to the training loop')
    runner = SimpleNamespace(alg=alg, learn=learn)
    result = capture_next_runner_auxiliary(runner, cfg, tmp_path/'snapshot', context=context)
    assert calls == [(1, False)]
    assert result['batch_size'] == 8
    assert result['valid_nonterminal_pairs'] == 7
    assert alg.learning_rate == old_lr / 1.5
    saved = torch.load(tmp_path/'snapshot/bundle.pt', weights_only=True)
    assert saved['learner_state']['ppo_optimizer_state_dict']['param_groups'][0]['lr'] == old_lr / 1.5
    assert saved['learner_state']['encoder_optimizer_state_dict']['param_groups'][0]['lr'] == old_lr / 1.5
    for key in ('actor_state_dict','critic_state_dict','target_encoder_state_dict','prototypes'):
        assert _same(before[key], alg.save()[key])
    for key in ('ppo_optimizer_state_dict','encoder_optimizer_state_dict'):
        assert _same(before[key]['state'], alg.save()[key]['state'])
    assert alg.completed_learning_iterations == before['completed_learning_iterations']
    assert '_update_encoders' not in vars(alg)
    assert _same(saved['learner_state'], alg.save())
    # The learner remains usable after instrumentation has been removed.
    alg.update()
    assert alg.completed_learning_iterations == before['completed_learning_iterations'] + 1


def test_capture_errors_are_not_mislabelled_as_success_and_hook_is_removed(tmp_path, fixture):
    from src.experiment_control.him_auxiliary_capture import capture_next_runner_auxiliary
    alg, _, cfg, context = fixture
    path = tmp_path/'exists'; path.mkdir()
    runner = SimpleNamespace(alg=alg, learn=lambda **kwargs: alg.update())
    with pytest.raises(FileExistsError):
        capture_next_runner_auxiliary(runner, cfg, path, context=context)
    assert '_update_encoders' not in vars(alg)
    assert not (path/'manifest.json').exists()


def test_unrelated_rollout_failure_propagates_instead_of_creating_a_snapshot(tmp_path, fixture):
    from src.experiment_control.him_auxiliary_capture import capture_next_runner_auxiliary
    alg, _, cfg, context = fixture
    def learn(**kwargs):
        raise ValueError('real observation contains NaN')
    with pytest.raises(ValueError, match='real observation'):
        capture_next_runner_auxiliary(SimpleNamespace(alg=alg, learn=learn), cfg, tmp_path/'s', context=context)
    assert '_update_encoders' not in vars(alg)
    assert not (tmp_path/'s').exists()


def test_missing_auxiliary_boundary_is_not_success(tmp_path, fixture):
    from src.experiment_control.him_auxiliary_capture import capture_next_runner_auxiliary
    alg, _, cfg, context = fixture
    with pytest.raises(RuntimeError, match='not reached'):
        capture_next_runner_auxiliary(SimpleNamespace(alg=alg, learn=lambda **kwargs: None),
                                      cfg, tmp_path/'s', context=context)
    assert '_update_encoders' not in vars(alg)


def test_capture_does_not_replace_an_existing_instrumentation_hook(tmp_path, fixture):
    from src.experiment_control.him_auxiliary_capture import capture_next_runner_auxiliary
    alg, _, cfg, context = fixture
    original = lambda batch: None
    alg._update_encoders = original
    with pytest.raises(RuntimeError, match='existing'):
        capture_next_runner_auxiliary(SimpleNamespace(alg=alg, learn=lambda **kwargs: None),
                                      cfg, tmp_path/'s', context=context)
    assert alg._update_encoders is original


def test_metadata_contract_requires_actual_parallel_scale_and_complete_teacher(tmp_path, fixture):
    from src.experiment_control.him_auxiliary_capture import validate_production_capture
    alg, batch, cfg, context = fixture
    manifest = {'batch_size': 49152, 'valid_nonterminal_pairs': 49000,
                'context': {'evidence_kind': 'real_rollout',
                            'scope': 'new_rollout_after_full_checkpoint_restore'}}
    validate_production_capture(manifest, num_envs=16384, rollout_steps=24, mini_batches=8)
    for key, value in [('batch_size', 96), ('batch_size', 49152.), ('valid_nonterminal_pairs', 49153)]:
        broken = deepcopy(manifest); broken[key] = value
        with pytest.raises(ValueError):
            validate_production_capture(broken, num_envs=16384, rollout_steps=24, mini_batches=8)
    synthetic = deepcopy(manifest); synthetic['context']['evidence_kind'] = 'synthetic_unit_fixture'
    with pytest.raises(ValueError, match='[Rr]eal'):
        validate_production_capture(synthetic, num_envs=16384, rollout_steps=24, mini_batches=8)


def test_capture_worker_cannot_use_local_gpu_even_when_cli_arguments_are_valid(tmp_path, monkeypatch):
    from scripts.capture_him_auxiliary import main
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    with pytest.raises(RuntimeError, match='server repository'):
        main(['--checkpoint', str(tmp_path/'c.pt'), '--output-dir', str(tmp_path/'s'),
              '--num-envs', '16384', '--ledger', str(tmp_path/'ledger.json'),
              '--stage', 'him_auxiliary_capture'])
    assert not (tmp_path/'s').exists()


def test_actual_rsl_runner_collects_next_teacher_without_an_extra_update(tmp_path, fixture):
    from tensordict import TensorDict
    from rsl_rl.runners import OnPolicyRunner
    from src.experiment_control.him_auxiliary_capture import capture_next_runner_auxiliary
    _, _, cfg, context = fixture
    class SyntheticEnv:
        num_envs, num_actions, device, cfg = 4, 12, 'cpu', {}
        def __init__(self):
            self.steps = 0
        def get_observations(self):
            v = torch.full((4, 3), float(self.steps))
            return TensorDict({'actor': torch.randn(4, 5, 47), 'critic': torch.randn(4, 64),
                               'target_encoder': torch.cat((torch.randn(4, 42), v), -1),
                               'velocity': v}, batch_size=[4])
        def step(self, actions):
            self.steps += 1
            return self.get_observations(), torch.ones(4), torch.tensor([self.steps == 2, False, False, False]), {}
    env = SyntheticEnv()
    runner = OnPolicyRunner(env, deepcopy(cfg), log_dir=None, device='cpu')
    runner.save = lambda *args, **kwargs: pytest.fail('Capture must not write a trained checkpoint')
    manifest = capture_next_runner_auxiliary(runner, cfg, tmp_path/'s', context=context)
    assert env.steps == cfg['num_steps_per_env'] == 2
    assert runner.alg.completed_learning_iterations == 0
    assert manifest['batch_size'] == 8 and manifest['valid_nonterminal_pairs'] == 7
    saved = torch.load(tmp_path/'s/bundle.pt', weights_only=True)
    assert sorted(saved['velocity_targets'][:, 0].tolist()) == [1.]*4 + [2.]*4
    assert torch.equal(saved['next_target_observations'][:, -3:], saved['velocity_targets'])
    assert not saved['learner_state']['ppo_optimizer_state_dict']['state']
    assert not saved['learner_state']['encoder_optimizer_state_dict']['state']
    assert '_update_encoders' not in vars(runner.alg)


def test_runner_factory_does_not_consume_supplied_architecture_evidence(tmp_path, fixture, monkeypatch):
    import mjlab.envs
    import mjlab.rl
    import mjlab.tasks.registry
    import mjlab.utils.os
    import mjlab.utils.torch
    import src.mujoco_warp_runtime as runtime
    import src.nan_diagnostics as diagnostics
    import scripts.run_lp_acrl_cycle as cycle
    from src.experiment_control.blind_training import create_runner
    _, _, cfg, _ = fixture
    before = deepcopy(cfg)
    writes = {}
    monkeypatch.setattr(runtime, 'configure_runtime', lambda: None)
    monkeypatch.setattr(runtime, 'write_runtime_provenance', lambda *a, **k: {})
    monkeypatch.setattr(cycle, 'validate_runtime_provenance', lambda *a: None)
    monkeypatch.setattr(mjlab.utils.torch, 'configure_torch_backends', lambda: None)
    monkeypatch.setattr(mjlab.utils.os, 'dump_yaml', lambda path, data: writes.update({path.name: deepcopy(data)}))
    monkeypatch.setattr(mjlab.envs, 'ManagerBasedRlEnv', lambda *a, **k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(mjlab.rl, 'RslRlVecEnvWrapper', lambda env, **k: env)
    monkeypatch.setattr(diagnostics, 'install_nan_diagnostics', lambda *a, **k: SimpleNamespace(bind_runner=lambda r: None))
    def construct(env, train_cfg, **kwargs):
        assert train_cfg == before
        train_cfg['algorithm'].pop('class_name')
        train_cfg['actor'].pop('class_name')
        return SimpleNamespace()
    monkeypatch.setattr(mjlab.tasks.registry, 'load_runner_cls', lambda task: construct)
    create_runner(16384, tmp_path, agent_cfg=cfg)
    assert cfg == before
    assert writes['agent.yaml'] == before


@pytest.fixture
def supervised(tmp_path):
    import hashlib
    root = tmp_path/'source'; root.mkdir()
    campaign = tmp_path/'campaign'; campaign.mkdir()
    required = ('src/tasks/velocity/rl/himactor.py',
                'src/tasks/velocity/rl/himencoder.py',
                'src/tasks/velocity/rl/himppo.py',
                'src/tasks/velocity/rl/himstorage.py',
                'scripts/capture_him_auxiliary.py',
                'src/experiment_control/him_auxiliary_capture.py',
                'src/experiment_control/him_auxiliary_audit.py',
                'src/experiment_control/blind_training.py')
    hashes = {}
    for name in required:
        p = root/name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text('frozen')
        hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (campaign/'source_hashes.json').write_text(json.dumps(hashes))
    contract = tmp_path/'goal_contract.json'
    contract.write_text(json.dumps({'limits': {'server_gpu_hours': 120}}))
    ledger = {'limit_gpu_seconds': 120*3600, 'consumed_gpu_seconds': 123.,
              'contract_sha256': hashlib.sha256(contract.read_bytes()).hexdigest(),
              'jobs': [{'pid': 1234, 'name': 'auxiliary_capture', 'status': 'running', 'campaign': str(campaign)}]}
    path = tmp_path/'gpu_ledger.json'; path.write_text(json.dumps(ledger))
    return root, campaign, path, ledger


def test_supervised_capture_checks_parent_budget_and_all_frozen_source(supervised):
    from src.experiment_control.him_auxiliary_capture import validate_supervised_job
    root, campaign, path, ledger = supervised
    result = validate_supervised_job(path, 'auxiliary_capture', root=root, parent_pid=1234)
    assert result['frozen_source_files_checked'] == 8 and result['supervisor_pid'] == 1234
    (root/'src/experiment_control/blind_training.py').write_text('changed')
    with pytest.raises(RuntimeError, match='source differs'):
        validate_supervised_job(path, 'auxiliary_capture', root=root, parent_pid=1234)


@pytest.mark.parametrize('case', ['no_parent_job', 'wrong_parent', 'wrong_stage', 'budget', 'identity', 'unfrozen_collector'])
def test_capture_cannot_run_outside_accounted_frozen_stage(supervised, case):
    from src.experiment_control.him_auxiliary_capture import validate_supervised_job
    root, campaign, path, ledger = supervised
    if case == 'no_parent_job':
        ledger['jobs'][0]['status'] = 'complete'
    elif case == 'wrong_parent':
        ledger['jobs'][0]['pid'] = 999
    elif case == 'wrong_stage':
        ledger['jobs'][0]['name'] = 'training'
    elif case == 'budget':
        ledger['consumed_gpu_seconds'] = ledger['limit_gpu_seconds']
    elif case == 'identity':
        ledger['contract_sha256'] = '0'*64
    elif case == 'unfrozen_collector':
        p = campaign/'source_hashes.json'; hashes = json.loads(p.read_text())
        hashes.pop('scripts/capture_him_auxiliary.py'); p.write_text(json.dumps(hashes))
    path.write_text(json.dumps(ledger))
    with pytest.raises(RuntimeError):
        validate_supervised_job(path, 'auxiliary_capture', root=root, parent_pid=1234)


def test_original_parallel_scale_is_read_as_yaml_data_without_loading_python_tags(tmp_path):
    from src.experiment_control.him_auxiliary_capture import read_checkpoint_num_envs
    p = tmp_path/'env.yaml'
    # The unrelated executable-looking tag must remain inert YAML syntax.
    p.write_text('scene:\n  num_envs: 16384\nevent: !!python/object/apply:os.system ["false"]\n')
    assert read_checkpoint_num_envs(p) == 16384
    p.write_text('scene:\n  num_envs: 96\n  num_envs: 16384\n')
    with pytest.raises(ValueError, match='ambiguous'):
        read_checkpoint_num_envs(p)
    p.write_text('scene:\n  num_envs: "16384"\n')
    with pytest.raises(ValueError, match='integer'):
        read_checkpoint_num_envs(p)


def test_campaign_capture_is_opt_in_and_serialized_by_existing_budget_runner(tmp_path):
    import sys
    from scripts.run_blind_locomotion_campaign import Campaign
    args = SimpleNamespace(output_dir=tmp_path/'campaign', seed=42,
                           ledger=tmp_path/'gpu_ledger.json', capture_auxiliary_at=[])
    campaign = Campaign(args)
    calls = []
    def run(stage, command, *, gpu=True, **kwargs):
        calls.append((stage, command, gpu))
        if not gpu:
            path = tmp_path/'campaign/him_auxiliary_2001_cpu_replay'
            path.mkdir(parents=True)
            (path/'result.json').write_text(json.dumps({'status': 'passed', 'cpu_only': True}))
    campaign.run = run
    assert campaign.capture_auxiliary(2001, Path('/model_2000.pt'), 16384) is None
    assert not calls
    args.capture_auxiliary_at = [2001]
    result = campaign.capture_auxiliary(2001, Path('/model_2000.pt'), 16384)
    assert len(calls) == 2 and calls[0][2] and not calls[1][2]
    stage, command, _ = calls[0]
    assert stage == 'him_auxiliary_2001'
    assert command[:4] == [sys.executable, '-u', '-m', 'scripts.capture_him_auxiliary']
    assert command[command.index('--num-envs')+1] == '16384'
    assert command[command.index('--ledger')+1] == str(args.ledger)
    assert command[command.index('--stage')+1] == stage
    assert calls[1][1][3] == 'scripts.replay_him_auxiliary'
    assert str(tmp_path/'campaign/him_auxiliary_2001/snapshot') in calls[1][1]
    assert result['status'] == 'passed' and result['cpu_only']
