"""Reproduction boundaries, not estimates of controller performance."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.experiment_control.him_failure_replay import (
    ReplayTrace, plan_failure_pair, plan_matched_pair, verify_replay_batch,
)


def fixture_pair():
    manifest = {
        'protocol_sha256': 'protocol', 'execution_sha256': 'execution',
        'protocol': {'tests_per_condition': 3, 'trials_per_test': 1, 'seed': 10},
        'batch_size': 3, 'compiled_physics': {'slopes': 'compiled'},
    }
    rows = [dict(condition='slopes_combined_r2', repeat=0, test=i, level=4,
                 terrain='slope', initial_sha=f'initial{i}', command_sha=f'command{i}',
                 cmd_vx=1.7, cmd_vy=.2, cmd_yaw=1.3, survival=1, failure='', samples=500,
                 end_time_s=10.) for i in range(3)]
    before, after = deepcopy(rows), deepcopy(rows)
    after[2].update(failure='patch_exit', survival=0, samples=350, end_time_s=7.)
    return manifest, before, after


def test_plan_preserves_original_batch_and_traces_same_failure_ids_in_both_weights():
    manifest, before, after = fixture_pair()
    plan = plan_failure_pair(manifest, manifest, before, after)
    assert plan.worlds == 3 and plan.tests == 3 and plan.seed == 10
    assert plan.traced_ids == (2,)
    observed = verify_replay_batch(plan, after, after)
    assert observed['matched_trial_identities'] == 3
    assert observed['traced'][0]['same_failure']
    observed = verify_replay_batch(plan, after, before)
    assert not observed['traced'][0]['same_failure']
    assert observed['traced'][0]['observed']['survival'] == 1
    assert len(before) == len(after) == 3


def test_frozen_batch_rejects_a_changed_origin_or_missing_row():
    manifest, before, after = fixture_pair()
    with pytest.raises(ValueError, match='identity'):
        plan_failure_pair(manifest, manifest, before, [dict(r, initial_sha='other') for r in after])
    with pytest.raises(ValueError, match='batch'):
        plan_failure_pair(manifest, manifest, before[:-1], after)
    with pytest.raises(ValueError, match='execution'):
        plan_failure_pair(manifest, dict(manifest, execution_sha256='other'), before, after)
    with pytest.raises(ValueError, match='No targeted'):
        plan_failure_pair(manifest, manifest, before, before)


def test_pure_translation_replay_includes_zero_yaw_and_low_speed_exits():
    manifest, before, after = fixture_pair()
    for rows in (before, after):
        for r in rows:
            r.update(condition='slopes_linear_r2', cmd_yaw=0.)
        rows[0].update(cmd_vx=.08, cmd_vy=-.21)
    before[0].update(failure='patch_exit', survival=0, samples=493, end_time_s=9.86)
    plan = plan_failure_pair(manifest, manifest, before, after, 'slopes_linear_r2')
    assert plan.terrain_kind == 'slopes' and plan.velocity_type == 'linear'
    assert plan.traced_ids == (0, 2) and plan.worlds == 3
    assert verify_replay_batch(plan, after, after)['matched_trial_identities'] == 3


def test_matched_angular_pair_can_trace_completed_trials_without_filtering_worlds():
    manifest, before, _ = fixture_pair()
    name = 'slopes_angular_r1'
    manifest['protocol']['conditions'] = [{'name': name}]
    rows = [dict(r, condition=name, cmd_vx=0., cmd_vy=0., cmd_yaw=.7) for r in before]
    observed = [dict(r, angular_error=.2) for r in rows]
    plan = plan_matched_pair(manifest, manifest, rows, observed, name, (2, 0))
    assert (plan.worlds, plan.tests, plan.velocity_type, plan.range_scale, plan.traced_ids) == (3, 3, 'angular', 1, (0, 2))
    assert verify_replay_batch(plan, rows, observed)['matched_trial_identities'] == 3
    for bad in ((1, 1), (3,), ()):
        with pytest.raises(ValueError, match='trace IDs'):
            plan_matched_pair(manifest, manifest, rows, observed, name, bad)
    with pytest.raises(ValueError, match='batch trials'):
        plan_matched_pair(manifest, manifest, rows, observed[:2], name, (0,))


def test_trace_records_applied_command_and_first_failure_not_later_reset():
    # Control step 0 is stationary preparation. Step 1 uses the target,
    # reaches the boundary, and the command manager already supplies *next* cmd.
    data = SimpleNamespace(
        root_link_pos_w=torch.tensor([[4., 0., .3], [4., 0., .3]]),
        root_link_quat_w=torch.tensor([[1., 0., 0., 0.]] * 2),
        root_link_lin_vel_w=torch.zeros(2, 3), root_link_lin_vel_b=torch.zeros(2, 3),
        root_link_ang_vel_b=torch.zeros(2, 3), projected_gravity_b=torch.tensor([[0., 0., -1.]] * 2),
    )
    sim = SimpleNamespace(data=SimpleNamespace(qpos=torch.zeros(2, 7), qvel=torch.zeros(2, 6)))
    contact = SimpleNamespace(data=SimpleNamespace(force=torch.zeros(2, 4, 3)))
    nonfoot = SimpleNamespace(data=SimpleNamespace(force=torch.zeros(2, 1, 3), found=torch.zeros(2, 1)))
    scene = type('Scene', (dict,), {})(robot=SimpleNamespace(data=data), thigh=contact, feet=contact)
    scene['nonfoot'] = nonfoot
    scene.env_origins = torch.zeros(2, 3)
    command = SimpleNamespace(command=torch.zeros(2, 3), active=torch.ones(2, dtype=torch.bool))
    env = SimpleNamespace(cfg=SimpleNamespace(decimation=2, auto_reset=False), num_envs=2, device='cpu',
                          scene=scene, sim=sim, obs_buf={'actor': torch.zeros(2, 5, 47)},
                          action_manager=SimpleNamespace(action=torch.zeros(2, 12)),
                          command_manager=SimpleNamespace(get_term=lambda _: command))
    trace = ReplayTrace(env, (1,), steps=3, nonfoot_sensor='nonfoot')
    trace.record_reset()
    for i in range(3):
        command.command[1, 0] = [0., 1.7, 0.][i]
        trace.record_input()
        command.command[1, 0] = 9.  # Next command is not the one used to step.
        data.root_link_pos_w[1, 0] = [4., 31.6, 50.][i]
        nonfoot.data.force[1, 0, 2] = [0., 123., 0.][i]
        nonfoot.data.found[1, 0] = [0., 1., 0.][i]
        trace.record_post_step()
        if i == 1:
            command.active[1] = False
            trace.record_reset()  # The initial state must not be replaced.
    np.testing.assert_allclose(trace.initial['world_position'][0], [4., 0., .3])
    arrays = trace.arrays()
    np.testing.assert_allclose(arrays['applied_command'][:, 0, 0], [0., 1.7, 0.])
    assert arrays['active'].tolist() == [[True], [True], [False]]
    np.testing.assert_array_equal(arrays['nonfoot_force'][:, 0, 0, 2], [0., 123., 0.])
    np.testing.assert_array_equal(arrays['nonfoot_found'][:, 0, 0], [0., 1., 0.])
    stats = trace.verify({1: dict(samples=1, survival=0, failure='patch_exit', end_time_s=.02, cmd_vx=1.7, cmd_vy=0., cmd_yaw=0.)},
                         settle_steps=1, dt=.02, patch_size=64.)
    assert stats[0]['first_event_step'] == 1
    assert stats[0]['maximum_offset_m'] == pytest.approx(31.6)
    with pytest.raises(ValueError, match='first failure'):
        trace.verify({1: dict(samples=1, survival=0, failure='thigh_contact', end_time_s=.02)},
                     settle_steps=1, dt=.02, patch_size=64.)


def test_supervisor_does_not_admit_a_running_pipeline_or_reached_cap():
    from scripts.run_him_failure_replay import BudgetExceeded, require_diagnostic_gap

    state = {'status': 'running', 'child_pid': 123, 'completed_updates': 16001}
    with pytest.raises(RuntimeError, match='diagnostic hold'):
        require_diagnostic_gap(state, [], 30001)
    with pytest.raises(RuntimeError, match='diagnostic hold'):
        require_diagnostic_gap(dict(state, status='failed', child_pid=None), [], 30001)
    with pytest.raises(BudgetExceeded, match='update cap'):
        require_diagnostic_gap(dict(state, status='needs_diagnosis', child_pid=None), [], 16001)


def test_equal_update_gpu_admission_checks_both_original_drivers(tmp_path):
    from scripts.run_him_failure_replay import admitted_replay_inputs

    before, after = tmp_path/'before.json', tmp_path/'after.json'
    state = {'status': 'needs_diagnosis', 'child_pid': None, 'driver_pid': 2**30,
             'completed_updates': 2001, 'stages': []}
    before.write_text(json.dumps(state))
    after.write_text(json.dumps(dict(state, status='running', child_pid=123)))
    args = SimpleNamespace(campaign_state=before, comparison_campaign_state=after)
    with pytest.raises(RuntimeError, match='actual diagnostic hold'):
        admitted_replay_inputs(args, {'limits': {'successful_updates_per_formal_run': 30001}}, [], {})


@pytest.mark.parametrize('marker', ['PAUSE', 'STOP'])
def test_equal_update_replay_respects_a_hold_on_either_campaign(tmp_path, monkeypatch, marker):
    from scripts.run_him_failure_replay import Campaign, ReplaySupervisor, UserHold

    first, second = tmp_path/'before', tmp_path/'after'
    first.mkdir()
    second.mkdir()
    replay = object.__new__(ReplaySupervisor)
    replay.args = SimpleNamespace(campaign_state=first/'state.json', comparison_campaign_state=second/'state.json')
    global_checks = []
    monkeypatch.setattr(Campaign, 'guard', lambda self: global_checks.append('global guard'))
    replay.guard()
    assert global_checks == ['global guard']
    for campaign in (first, second):
        hold = campaign/marker
        hold.touch()
        with pytest.raises(UserHold, match=marker):
            replay.guard()
        hold.unlink()
    assert global_checks == ['global guard']


def test_worker_cannot_open_local_gpu_or_input_files(tmp_path, monkeypatch):
    from scripts.run_him_failure_replay import main
    from src.experiment_control import server_runtime

    monkeypatch.setattr(server_runtime.socket, 'gethostname', lambda: 'unapproved-workstation')
    output = tmp_path/'must-not-exist'
    with pytest.raises(RuntimeError, match='GPU experiments require|Unapproved GPU host'):
        main(['--worker', '--ledger', str(tmp_path/'ledger.json'), '--campaign-state', str(tmp_path/'state.json'),
              '--output-dir', str(output), '--references', 'not-there-1', 'not-there-2'])
    assert not output.exists()


@pytest.mark.parametrize('capture_policy_inputs,trace_ids', [(False, None), (True, None), (True, (0, 2))])
def test_replay_cli_gets_training_seed_from_verified_reference(tmp_path, monkeypatch, capture_policy_inputs, trace_ids):
    from scripts import run_him_failure_replay as replay
    from scripts import run_blind_locomotion_campaign as supervisor
    from src.experiment_control.him_failure_replay import ReplayPlan

    contract = tmp_path/'goal_contract.json'
    ledger = tmp_path/'ledger.json'
    reference_state = tmp_path/'state.json'
    output = tmp_path/'out'
    refs = [tmp_path/label for label in ('before', 'after')]
    for path in refs:
        path.mkdir()
    contract.write_text(json.dumps({
        'limits': {'server_gpu_hours': 120, 'major_candidate_training_configurations': 8,
                   'successful_updates_per_formal_run': 30001},
        'evaluation': {'formal': {'independent_training_seeds': [42, 43, 44]}},
    }))
    ledger.write_text(json.dumps({'contract_sha256': replay.sha(contract), 'limit_gpu_seconds': 432000,
                                  'jobs': [], 'consumed_gpu_seconds': 0, 'candidate_configurations': []}))
    reference_state.write_text(json.dumps({'seed': 43, 'status': 'needs_diagnosis', 'child_pid': None,
                                           'driver_pid': 2**30, 'completed_updates': 22001, 'stages': []}))

    # Cut only external server/benchmark boundaries; exercise the real CLI,
    # locks, ledger admission, Campaign construction, and published state.
    monkeypatch.setattr(replay, 'require_server_workspace', lambda root: root)
    monkeypatch.setattr(replay, 'GPU_LOCK', tmp_path/'gpu.lock')
    monkeypatch.setattr(replay, 'source_paths', lambda: [])
    monkeypatch.setattr(replay, 'FILES', ('scripts/run_him_failure_replay.py',))
    monkeypatch.setattr(replay, 'validate_selected_runtime', lambda path: None)
    monkeypatch.setattr(supervisor, 'validate_selected_runtime', lambda path: None)
    monkeypatch.setattr(replay.subprocess, 'check_output', lambda *a, **kw: '')
    def checked_plan(*args):
        assert args[3] == (None if trace_ids is None else list(trace_ids))
        return ReplayPlan('slopes_linear_r2', 'slopes', 20261010, 512, 512, (131,)), []

    monkeypatch.setattr(replay, 'verified_plan', checked_plan)

    def stop_before_gpu(self, stage, command, **kwargs):
        ready = json.loads((output/'state.json').read_text())
        assert ready['seed'] == 43
        assert ready['evaluation_seed'] == 20261010
        assert ready['training_started'] is False
        assert ready['capture_policy_inputs'] is capture_policy_inputs
        assert ('--capture-policy-inputs' in command) is capture_policy_inputs
        assert ('--trace-ids' in command) is (trace_ids is not None)
        if trace_ids is not None:
            assert command[command.index('--trace-ids')+1:] == [str(i) for i in trace_ids]
        assert '--comparison-campaign-state' not in command
        assert kwargs == {'gpu': True, 'timeout_seconds': 900}
        raise RuntimeError('CPU test reached GPU launch boundary')

    monkeypatch.setattr(replay.ReplaySupervisor, 'run', stop_before_gpu)
    with pytest.raises(RuntimeError, match='CPU test reached GPU launch boundary'):
        replay.main(['--ledger', str(ledger), '--campaign-state', str(reference_state),
                     '--output-dir', str(output), '--references', *(str(d) for d in refs),
                     *(['--capture-policy-inputs'] if capture_policy_inputs else []),
                     *(['--trace-ids', *(str(i) for i in trace_ids)] if trace_ids is not None else [])])


def test_worker_selects_pinned_runtime_before_frozen_protocol_imports(tmp_path, monkeypatch):
    from scripts import run_him_failure_replay as replay

    events = []
    contract = tmp_path/'contract.json'
    contract.write_text('{}')
    monkeypatch.setattr(replay, 'require_supervised_job', lambda *a, **kw: (
        events.append('supervision') or {'campaign': str(tmp_path)}))
    monkeypatch.setattr(replay, 'configure_replay_runtime', lambda: events.append('runtime'))

    def verified_plan(*args):
        assert events == ['supervision', 'runtime']
        raise RuntimeError('CPU test reached frozen protocol verification')

    monkeypatch.setattr(replay, 'verified_plan', verified_plan)
    with pytest.raises(RuntimeError, match='CPU test reached frozen protocol verification'):
        replay.worker(SimpleNamespace(ledger=tmp_path/'ledger.json', output_dir=tmp_path/replay.STAGE,
                                      contract=contract, references=[], condition='slopes_linear_r2',
                                      comparison_campaign_state=None))


@pytest.mark.parametrize('capture', [False, True])
def test_chronological_cpu_plan_does_not_require_an_equal_update_campaign(tmp_path, monkeypatch, capsys, capture):
    from scripts import run_him_failure_replay as replay
    from src.experiment_control.him_failure_replay import ReplayPlan

    contract = tmp_path/'goal_contract.json'
    contract.write_text('{}')
    state = tmp_path/'state.json'
    state.write_text('{}')
    ledger = tmp_path/'ledger.json'
    ledger.write_text('{"consumed_gpu_seconds":42}')
    refs = [tmp_path/name for name in ('before', 'after')]
    for ref in refs:
        ref.mkdir()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setattr(replay, 'require_server_workspace', lambda root: root)
    monkeypatch.setattr(replay, 'configure_replay_runtime', lambda: None)

    def checked_plan(contract, references, condition, trace_ids):
        assert references == refs
        assert condition == 'slopes_combined_r2'
        assert trace_ids == ([0, 2] if capture else None)
        return ReplayPlan(condition, 'slopes', 20261010, 512, 512, (0, 2)), []

    monkeypatch.setattr(replay, 'verified_plan', checked_plan)
    replay.main(['--ledger', str(tmp_path/'ledger.json'), '--campaign-state', str(state),
                 '--references', *(str(ref) for ref in refs), '--plan-only',
                 *(['--capture-policy-inputs', '--trace-ids', '0', '2'] if capture else [])])
    result = json.loads(capsys.readouterr().out)
    assert result['gpu_work_started'] is False
    assert result['comparison'] is None
    assert result['plan']['worlds'] == result['plan']['tests'] == 512
    assert (tmp_path/'state.json').read_text() == '{}'
    assert ledger.read_text() == '{"consumed_gpu_seconds":42}'


def test_explicit_chronological_worlds_require_actor_input_capture(tmp_path):
    from scripts import run_him_failure_replay as replay
    with pytest.raises(SystemExit):
        replay.main(['--ledger', str(tmp_path/'ledger.json'), '--campaign-state', str(tmp_path/'state.json'),
                     '--references', str(tmp_path/'before'), str(tmp_path/'after'),
                     '--trace-ids', '0', '2', '--plan-only'])
