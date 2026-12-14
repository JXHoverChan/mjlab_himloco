"""A reviewed resume must not bypass update, behavior, source or budget identity."""
import copy
import json
from pathlib import Path

import pytest

from scripts.continue_blind_locomotion_campaign import digest, validate_review


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    source = tmp_path / 'frozen'
    source.mkdir()
    (source / 'policy.py').write_text('original source')
    checkpoint = source / 'model_2000.pt'
    checkpoint.write_bytes(b'completed checkpoint')
    previous = dict(version='2.12', status='needs_diagnosis', stage='posture_admission_review',
        source_root=str(source), driver_pid=10, child_pid=None, completed_updates=2001,
        seed=42, selected_num_envs=16384, checkpoint=str(checkpoint),
        preflight_complete=True, startup_verified=True,
        posture_assessments={'2001': dict(assessment_schema='original-backend-nominal-posture-v2-onset',
            accepted=True, accepted_runs=28, total_runs=28)})
    review = dict(schema='reviewed-blind-continuation-v1', decision='continue_unchanged_configuration',
        version='2.12', reward_profile='paper_aligned', source_root=str(source),
        completed_updates=2001, seed=42, num_envs=16384, milestones=[5401],
        configuration_id='already_charged', checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
        max_wall_hours=8.)
    verified = dict(status='passed', completed_updates=2001, checkpoint_sha256=digest(checkpoint),
        all_28_raw_posture_recomputed_exactly=True, runtime_and_dependency_verified=True,
        tracking_conditions=18, tracking_trials=9216)
    review['independent_cpu_verification'] = verified
    for key in ('previous_state', 'posture_reference', 'initial_state_proof',
                'previous_source_manifest', 'cpu_verification_receipt', 'tracking_assessment'):
        path = tmp_path / (key + '.json')
        value = (previous if key == 'previous_state' else verified if key == 'cpu_verification_receipt'
                 else {'policy.py': digest(source / 'policy.py')} if key == 'previous_source_manifest' else {})
        write(path, value)
        review[key] = str(path)
    review['artifacts_sha256'] = {review[key]: digest(review[key]) for key in
        ('previous_state', 'posture_reference', 'initial_state_proof', 'previous_source_manifest',
         'cpu_verification_receipt', 'tracking_assessment', 'checkpoint')}
    kwargs = dict(version='2.12', reward_profile='paper_aligned', source_root=source,
        candidate_configurations=['already_charged'], process_alive=lambda pid: False)
    return review, previous, kwargs


def test_admits_only_the_reviewed_unchanged_resume(tmp_path):
    review, previous, kwargs = fixture(tmp_path)
    assert validate_review(review, previous, **kwargs) == [5401]


@pytest.mark.parametrize('defect', [
    'driver_alive', 'child_recorded', 'not_terminal', 'preflight_missing', 'wrong_root',
    'wrong_profile', 'wrong_seed', 'wrong_env_count', 'boolean_update', 'wrong_update',
    'quality_failed', 'settled_only_quality', 'duplicate_targets', 'old_target',
    'above_update_cap', 'new_candidate', 'checkpoint_changed', 'wrong_checkpoint_name',
    'source_changed', 'receipt_changed', 'artifact_unbound', 'runtime_unverified', 'unbounded_wall',
])
def test_rejects_unreviewed_or_inconsistent_continuation(tmp_path, defect):
    review, previous, kwargs = fixture(tmp_path)
    if defect == 'driver_alive': kwargs['process_alive'] = lambda pid: True
    elif defect == 'child_recorded': previous['child_pid'] = 11
    elif defect == 'not_terminal': previous['status'] = 'running'
    elif defect == 'preflight_missing': previous['preflight_complete'] = False
    elif defect == 'wrong_root': kwargs['source_root'] = tmp_path
    elif defect == 'wrong_profile': kwargs['reward_profile'] = 'other'
    elif defect == 'wrong_seed': review['seed'] = 43
    elif defect == 'wrong_env_count': review['num_envs'] = 12288
    elif defect == 'boolean_update': review['completed_updates'] = True
    elif defect == 'wrong_update': review['completed_updates'] = 1901
    elif defect == 'quality_failed': previous['posture_assessments']['2001']['accepted'] = False
    elif defect == 'settled_only_quality': previous['posture_assessments']['2001']['assessment_schema'] = 'old'
    elif defect == 'duplicate_targets': review['milestones'] = [5401, 5401]
    elif defect == 'old_target': review['milestones'] = [2001]
    elif defect == 'above_update_cap': review['milestones'] = [30002]
    elif defect == 'new_candidate': kwargs['candidate_configurations'] = []
    elif defect == 'checkpoint_changed': Path(review['checkpoint']).write_bytes(b'changed')
    elif defect == 'wrong_checkpoint_name': review['checkpoint'] = str(tmp_path / 'model_1900.pt')
    elif defect == 'source_changed': (kwargs['source_root'] / 'policy.py').write_text('changed')
    elif defect == 'receipt_changed':
        write(Path(review['cpu_verification_receipt']), {})
        review['artifacts_sha256'][review['cpu_verification_receipt']] = digest(review['cpu_verification_receipt'])
    elif defect == 'artifact_unbound': review['artifacts_sha256'].pop(review['initial_state_proof'])
    elif defect == 'runtime_unverified': review['independent_cpu_verification']['runtime_and_dependency_verified'] = False
    elif defect == 'unbounded_wall': review['max_wall_hours'] = float('inf')
    with pytest.raises(ValueError):
        validate_review(review, previous, **kwargs)


@pytest.mark.parametrize('posture_passes', [True, False])
def test_real_supervisor_dispatches_resume_and_stops_for_review(tmp_path, monkeypatch, posture_passes):
    """Exercise main() with subprocess boundaries replaced; never create a simulation."""
    from argparse import Namespace
    import sys
    from scripts import continue_blind_locomotion_campaign as continuation
    from scripts import run_blind_locomotion_campaign as driver
    from scripts import run_lp_acrl_cycle as cycle
    from src.experiment_control import server_runtime, blind_campaign

    review, previous, _ = fixture(tmp_path)
    # The fixture is a frozen 2.12 run, independent of today's release label.
    monkeypatch.setattr(blind_campaign, 'VERSION', review['version'])
    previous['stages'] = [dict(completed_updates=2001, assessment={})]
    write(Path(review['previous_state']), previous)
    write(Path(review['posture_reference']), dict(num_envs=16384, admitted_num_envs=[12288, 16384],
        immutable_artifacts_sha256={}))
    for name in ('previous_state', 'posture_reference'):
        review['artifacts_sha256'][review[name]] = digest(review[name])
    contract = tmp_path / 'goal_contract.json'
    write(contract, {'frozen': True})
    ledger = tmp_path / 'ledger.json'
    write(ledger, {})
    review.update(contract=str(contract), contract_sha256=digest(contract), ledger=str(ledger),
        baseline=str(tmp_path/'baseline'), reference=str(tmp_path/'reference'))
    admission = tmp_path / 'review.json'
    write(admission, review)
    output = tmp_path / 'continuation'
    calls = []
    evaluations = []

    class FakeCampaign:
        def __init__(self, args):
            self.args = args
            self.output = args.output_dir
            self.reused_artifacts = {}
        def initialize(self):
            self.output.mkdir()
            write(self.output/'plan.json', {'contract_sha256': review['contract_sha256']})
            self.contract_sha = review['contract_sha256']
            self.fingerprints = {}
            self.ledger = {'candidate_configurations': ['already_charged']}
            self.state = dict(status='running', posture_assessments={})
        def guard(self):
            assert 'policy.py' in self.fingerprints
            for path, expected in self.reused_artifacts.items():
                assert digest(path) == expected
        def publish(self):
            write(self.output/'state.json', self.state)
        def validate_cli_contract(self): pass
        def stop_child(self): pass
        def run(self, name, command, **kwargs):
            calls.append((name, command, kwargs))
            if name == 'train_5401':
                assert command[command.index('--checkpoint-file')+1] == previous['checkpoint']
                assert command[command.index('--agent.resume')+1] == 'True'
                assert command[command.index('--env.scene.num-envs')+1] == '16384'
                run = tmp_path/'fake_run'
                run.mkdir()
                write(self.output/'train_5401/run_directory.json', {'run_dir': str(run)})
                cp = run/'model_5400.pt'
                cp.write_bytes(b'fake worker output')
                write(run/'params/runtime_rank0.json', {})
                write(run/'checkpoint_complete.json', dict(completed_updates=5401,
                    sha256=digest(cp), nan_guard_enabled=True, guard_class='TrainingNanGuard'))
        def benchmark(self, target, checkpoint, seed):
            evaluations.append(seed)
            if seed == 20261010:
                self.state['posture_assessments'][str(target)] = dict(accepted=posture_passes,
                    accepted_runs=28 if posture_passes else 27, total_runs=28)
            return dict(numerical_thresholds_passed=False)

    monkeypatch.setattr(driver, 'Campaign', FakeCampaign)
    monkeypatch.setattr(cycle, 'validate_runtime_provenance', lambda value: None)
    monkeypatch.setattr(server_runtime, 'GPU_LOCK', tmp_path/'gpu.lock')
    monkeypatch.setattr(server_runtime, 'require_server_workspace', lambda path: path)
    # The fake predecessor PID is explicitly absent in this process model.
    original_exists = Path.exists
    monkeypatch.setattr(Path, 'exists', lambda p: False if str(p) == '/proc/10' else original_exists(p))
    monkeypatch.setattr(sys, 'argv', ['continue', '--source-root', review['source_root'],
        '--review', str(admission), '--output-dir', str(output)])
    continuation.main()
    state = json.loads((output/'state.json').read_text())
    assert [name for name, _, _ in calls] == ['train_5401', 'checkpoint_5401']
    check_command = calls[1][1]
    assert check_command[check_command.index('--curriculum-score') + 1] == 'epte_sp'
    assert evaluations == ([20261010, 20261110] if posture_passes else [20261010])
    assert state['status'] == 'needs_diagnosis'
    assert state['stage'] == 'posture_admission_review'
    assert state['training_continuation_admitted'] is False
    assert state['completed_updates'] == 5401
    plan = json.loads((output/'plan.json').read_text())
    assert plan['milestones'] == [5401] and plan['new_candidate_charged'] is False


@pytest.mark.parametrize('use_epte,score',[(True,'epte_sp'),(False,'episode_return')])
def test_reviewed_continuation_declares_the_checkpoint_score_unit(use_epte,score):
    from scripts.continue_blind_locomotion_campaign import checkpoint_validation_command
    command=checkpoint_validation_command('/python','/model.pt',16001,'/proof.json',use_epte_score=use_epte)
    assert command[command.index('--curriculum-score')+1]==score
    assert command[command.index('--expected')+1]=='16001'
    assert command[command.index('--initial-state-proof')+1]=='/proof.json'


def transition_fixture(tmp_path):
    review,previous,kwargs=fixture(tmp_path)
    old=Path(previous['source_root']);new=tmp_path/'new_release';new.mkdir()
    label='src/experiment_control/him_interface_recipe.py'
    (old/label).parent.mkdir(parents=True);(new/label).parent.mkdir(parents=True)
    recipe="VERSION = '2.12'\nACTION_CLIP = 100.0\nUSE_EPTE_SCORE = True\n"
    (old/label).write_text(recipe);(new/label).write_text(recipe.replace('2.12','2.13'))
    (new/'policy.py').write_bytes((old/'policy.py').read_bytes())
    supervisor=new/'scripts/continue_blind_locomotion_campaign.py';supervisor.parent.mkdir()
    supervisor.write_text('reviewed supervised continuation')
    write(Path(review['previous_source_manifest']),{'policy.py':digest(old/'policy.py'),label:digest(old/label)})
    previous.update(stage='assessment_recovery_review',assessment_only_recovery=True,new_successful_updates=0)
    write(Path(review['previous_state']),previous)
    review.update(version='2.13',source_root=str(new),source_transition={
        'kind':'version-label-and-supervisor-only','previous_version':'2.12','new_version':'2.13',
        'supervisor_sha256':digest(supervisor)})
    for name in ('previous_state','previous_source_manifest'):
        review['artifacts_sha256'][review[name]]=digest(review[name])
    review['artifacts_sha256'][str(supervisor)]=digest(supervisor)
    kwargs.update(version='2.13',source_root=new)
    return review,previous,kwargs,old,new,supervisor


def test_reviewed_minor_release_can_continue_after_completed_assessment_recovery(tmp_path):
    review,previous,kwargs,*_=transition_fixture(tmp_path)
    assert validate_review(review,previous,**kwargs)==[5401]


@pytest.mark.parametrize('defect',['unreviewed','policy','old_source','recipe','supervisor','module_version','unfinished_assessment'])
def test_minor_release_cannot_hide_algorithm_or_source_changes(tmp_path,defect):
    review,previous,kwargs,old,new,supervisor=transition_fixture(tmp_path)
    if defect=='unreviewed':review.pop('source_transition')
    elif defect=='policy':(new/'policy.py').write_text('changed algorithm')
    elif defect=='old_source':(old/'policy.py').write_text('mutated frozen predecessor')
    elif defect=='recipe':
        p=new/'src/experiment_control/him_interface_recipe.py';p.write_text(p.read_text().replace('100.0','1.0'))
    elif defect=='supervisor':review['source_transition']['supervisor_sha256']='wrong'
    elif defect=='module_version':
        review['version']='3.0';kwargs['version']='3.0';review['source_transition']['new_version']='3.0'
    elif defect=='unfinished_assessment':previous['new_successful_updates']=1
    with pytest.raises(ValueError):validate_review(review,previous,**kwargs)
