import pytest
from src.experiment_control.blind_campaign import training_command, select_capacity, engineering_plateau
from src.experiment_control.blind_training import BLIND_REWARD_PROFILES


def test_train_is_explicit_fresh_then_successful_count_resume():
    cmd=training_command('python','/server','/stage',501,'2.0',num_envs=24576)
    def arg(flag):return cmd[cmd.index(flag)+1]
    assert arg('--env.lp-acrl.patch-size')=='128'
    assert arg('--reward-profile')=='paper_aligned'
    assert arg('--agent.resume')=='False'
    assert arg('--agent.max-iterations')=='30001'
    assert arg('--agent.algorithm.num-mini-batches')=='8'
    assert arg('--enable-nan-guard')=='True'
    assert '--checkpoint-file' not in cmd
    resumed=training_command('python','/server','/stage',2001,'2.0',num_envs=24576,checkpoint='/m500.pt')
    assert resumed[resumed.index('--checkpoint-file')+1]=='/m500.pt'
    with pytest.raises(ValueError): training_command('p','/s','/a',30002,'x',num_envs=12288)
    with pytest.raises(ValueError): training_command('p','/s','/a',501,'x',num_envs=6144)


def capacity(n,rate):
    return dict(status='passed',num_envs=n,rollout_steps=24,optimizer_epochs=5,minibatches=8,
                all_sensors_and_diagnostics=True,environment_steps_per_second=rate)


def test_selection_uses_real_complete_update_throughput_not_largest_batch():
    assert select_capacity([capacity(12288,5000),capacity(24576,7000),capacity(32768,6000)])['num_envs']==24576
    bad=capacity(32768,9000);bad['all_sensors_and_diagnostics']=False
    with pytest.raises(ValueError):select_capacity([capacity(12288,5000),bad])


def stage(n,e):
    return {'completed_updates':n,'assessment':{'macro':{
        'linear_error': {'error':e,'maximum':.09105,'passed':e<=.09105},
    }}}


def test_plateau_only_after_three_post10001_nodes_and_sufficient_spacing():
    assert not engineering_plateau([stage(501,.3),stage(2001,.3),stage(5401,.3)])
    assert not engineering_plateau([stage(10001,.2),stage(11001,.2),stage(12001,.2)])
    assert engineering_plateau([stage(10001,.2),stage(16001,.199),stage(22001,.2)])
    assert not engineering_plateau([stage(10001,.2),stage(16001,.194),stage(22001,.196)])


@pytest.mark.parametrize('errors',[(.175680704586566,.1774802690082964,.17309631125630268),
                                    (.1738323612608407,.17668072144013514,.17075726665542137)])
def test_22001_archived_assessment_schema_signals_plateau(errors):
    assert engineering_plateau([stage(n,e) for n,e in zip((10001,16001,22001),errors,strict=True)])


def test_release_manifest_requires_auxiliary_worker_and_its_module(tmp_path, monkeypatch):
    from scripts import run_blind_locomotion_campaign as driver
    monkeypatch.setattr(driver,'ROOT',tmp_path)
    monkeypatch.setattr(driver,'source_paths',lambda: [])
    with pytest.raises(FileNotFoundError,match='scripts/capture_him_auxiliary.py'):
        driver.campaign_source_paths()
    names=('scripts/run_blind_locomotion_campaign.py','scripts/benchmark_blind_locomotion_training.py',
           'scripts/capture_him_auxiliary.py','scripts/replay_him_auxiliary.py',
           'scripts/migrate_him_curriculum_score.py',
           'src/experiment_control/him_auxiliary_capture.py','src/experiment_control/him_auxiliary_audit.py')
    for name in names:
        path=tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('fixture\n')
    assert set(driver.campaign_source_paths()) == {tmp_path/name for name in names}
    with pytest.raises(FileNotFoundError,match='scripts/capture_him_actuation.py'):
        driver.campaign_source_paths(capture_actuation=True)


@pytest.mark.parametrize('profile', BLIND_REWARD_PROFILES)
def test_actual_initial_admission_command_accepts_every_training_recipe(tmp_path, monkeypatch, profile):
    from argparse import Namespace
    from scripts import run_blind_locomotion_campaign as driver
    from scripts.check_lp_initial_states import build_parser

    monkeypatch.setattr(driver, 'REWARD_PROFILE', profile)
    campaign = driver.Campaign(Namespace(output_dir=tmp_path, seed=42, env_counts=[16384]))
    command = campaign.initial_state_command(16384)
    parsed = build_parser().parse_args(command[4:])
    assert command[1:4] == ['-u', '-m', 'scripts.check_lp_initial_states']
    assert parsed.reward_profile == profile
    assert parsed.num_envs == 16384 and parsed.steps == 240 and parsed.seed == 42
    assert parsed.terminate_body_ground_contact is driver.TERMINATE_BODY_GROUND_CONTACT
    assert parsed.output_dir == tmp_path / 'admission'
    campaign.validate_cli_contract()
    import json
    receipt = json.loads((tmp_path / 'cli_contract.json').read_text())
    assert receipt['status'] == 'passed' and receipt['gpu_used'] is False
    assert receipt['reward_profile'] == profile


def test_initial_admission_rejects_unknown_recipe_before_gpu_work(tmp_path, monkeypatch):
    from argparse import Namespace
    from scripts import run_blind_locomotion_campaign as driver

    monkeypatch.setattr(driver, 'REWARD_PROFILE', 'unregistered_recipe')
    campaign = driver.Campaign(Namespace(output_dir=tmp_path, seed=42, env_counts=[16384]))
    with pytest.raises(SystemExit) as error:
        campaign.validate_cli_contract()
    assert error.value.code == 2
    assert not (tmp_path / 'cli_contract.json').exists()
    assert campaign.child is None and campaign.job_started is None


def test_real_campaign_loop_stops_at_first_failed_posture_node(tmp_path, monkeypatch):
    """A collected 24/28 result must prevent the next training subprocess."""
    import json
    from argparse import Namespace
    from scripts import run_blind_locomotion_campaign as driver

    output = tmp_path / 'campaign'
    output.mkdir()
    geometry = tmp_path / 'geometry.json'
    geometry.write_text('{}')
    (tmp_path / 'runtime.json').write_text('{}')
    monkeypatch.setattr(driver, 'MILESTONES', (501, 2001))
    monkeypatch.setattr(driver, 'validate_gate', lambda *a, **k: {'source_sha256': 'fixture', 'compared_raycast_sensors': ['terrain_scan','foot_height_scan','him_base_height_scan']})
    monkeypatch.setattr(driver, 'validate_runtime_provenance', lambda value: None)
    args = Namespace(output_dir=output, seed=42, geometry_proof=geometry,
        reuse_verified_campaign=None, env_counts=[16384], audit_checkpoint=tmp_path / 'audit.pt',
        max_wall_hours=1, capture_auxiliary_at=[], capture_actuation_at=[],
        posture_reference=tmp_path / 'reviewed_admission.json')
    owner = driver.Campaign(args)
    owner.contract = {'limits': {'major_candidate_training_configurations': 8}}
    owner.ledger = {'candidate_configurations': []}
    owner.posture_reference = {'num_envs': 16384}
    owner.initialize = lambda: None
    owner.validate_cli_contract = lambda: None
    owner.publish = lambda: None
    calls = []

    def run(stage, command, **kwargs):
        calls.append(stage)
        if stage == 'capacity_16384':
            folder = output / stage
            folder.mkdir()
            value = capacity(16384, 12345)
            value.update(seed=42, terminate_body_ground_contact=True)
            (folder / 'result.json').write_text(json.dumps(value))
        elif stage == 'initial_state_admission':
            folder = output / 'admission'
            folder.mkdir()
            (folder / 'result.json').write_text(json.dumps({
                'status': 'passed', 'terminate_body_ground_contact': True,
                'terminations': ['body_ground_contact'], 'body_ground_failed_episodes': 1,
                'body_ground_nonfailures': 0}))
        elif stage == 'train_501':
            folder = tmp_path / 'saved_run'
            (folder / 'params').mkdir(parents=True)
            (folder / 'params/runtime_rank0.json').write_text('{}')
            checkpoint = folder / 'model_500.pt'
            checkpoint.write_text('frozen checkpoint fixture')
            (output / stage / 'run_directory.json').write_text(json.dumps({'run_dir': str(folder)}))
            (folder / 'checkpoint_complete.json').write_text(json.dumps({
                'completed_updates': 501, 'sha256': driver.sha(checkpoint),
                'nan_guard_enabled': True, 'guard_class': 'TrainingNanGuard'}))
        elif stage == 'train_2001':
            pytest.fail('Training advanced after a failed basic-posture assessment')

    def benchmark(target, checkpoint, seed):
        owner.state.setdefault('posture_assessments', {})[str(target)] = {
            'directory': str(output / f'posture_{target}'), 'sha256': 'validated-artifact',
            'accepted': False, 'accepted_runs': 24, 'total_runs': 28,
            'assessment_schema': 'original-backend-nominal-posture-v2-onset'}
        return {'numerical_thresholds_passed': False, 'directory': str(output / 'tracking')}

    owner.run = run
    owner.benchmark = benchmark
    owner.capture_auxiliary = lambda *a: None
    owner.capture_actuation = lambda *a: None
    owner.execute()
    assert 'train_501' in calls and 'train_2001' not in calls
    assert owner.ledger['candidate_configurations']==[f'{driver.VERSION}-body-ground-paper-aligned-env16384-mb8']
    assert owner.state['status'] == 'needs_diagnosis'
    assert owner.state['stage'] == 'posture_admission_review'
    assert owner.state['training_continuation_admitted'] is False
    assert owner.state['stages'][0]['posture_assessment']['accepted_runs'] == 24


def test_posture_review_requires_complete_consistent_evidence(tmp_path):
    from argparse import Namespace
    from scripts import run_blind_locomotion_campaign as driver
    owner = driver.Campaign(Namespace(output_dir=tmp_path, seed=42))
    owner.posture_reference = {'num_envs': 16384}
    owner.publish = lambda: None
    entry = {'completed_updates': 501}
    with pytest.raises(RuntimeError, match='basic-posture evidence'):
        owner.review_posture_progress(entry)
    for value in (
        {'accepted': True, 'accepted_runs': 24, 'total_runs': 28},
        {'accepted': True, 'accepted_runs': 28, 'total_runs': 27},
        {'accepted': 'true', 'accepted_runs': 28, 'total_runs': 28},
    ):
        owner.state['posture_assessments'] = {'501': dict(value,
            assessment_schema='original-backend-nominal-posture-v2-onset')}
        with pytest.raises(RuntimeError, match='basic-posture evidence'):
            owner.review_posture_progress(entry)
    assert not owner.state['stages']


def test_passing_screening_admits_next_segment_but_final_node_still_needs_review(tmp_path, monkeypatch):
    from argparse import Namespace
    from scripts import run_blind_locomotion_campaign as driver
    monkeypatch.setattr(driver, 'MILESTONES', (501, 2001))
    owner = driver.Campaign(Namespace(output_dir=tmp_path, seed=42))
    owner.posture_reference = {'num_envs': 16384}
    owner.publish = lambda: None
    owner.state['posture_assessments'] = {str(n): {
        'accepted': True, 'accepted_runs': 28, 'total_runs': 28,
        'assessment_schema': 'original-backend-nominal-posture-v2-onset'} for n in (501, 2001)}
    assert owner.review_posture_progress({'completed_updates': 501}) is False
    assert owner.state['training_continuation_admitted'] is True
    assert owner.review_posture_progress({'completed_updates': 2001}) is True
    assert owner.state['training_continuation_admitted'] is False
    assert owner.state['stage'] == 'posture_admission_review'


def test_missing_posture_admission_is_rejected_before_server_or_gpu_access(tmp_path):
    from argparse import Namespace
    from scripts import run_blind_locomotion_campaign as driver
    owner = driver.Campaign(Namespace(output_dir=tmp_path, seed=42))
    with pytest.raises(ValueError, match='basic-posture admission'):
        owner.execute()
    assert not tmp_path.joinpath('state.json').exists()


def test_old_settled_only_result_cannot_admit_further_training(tmp_path):
    from argparse import Namespace
    from scripts import run_blind_locomotion_campaign as driver
    owner = driver.Campaign(Namespace(output_dir=tmp_path, seed=42))
    owner.posture_reference = {'num_envs': 16384}
    owner.publish = lambda: None
    owner.state['posture_assessments'] = {'501': {
        'accepted': True, 'accepted_runs': 28, 'total_runs': 28,
        'assessment_schema': 'original-backend-nominal-posture-v1'}}
    with pytest.raises(RuntimeError, match='basic-posture evidence'):
        owner.review_posture_progress({'completed_updates': 501})
    assert not owner.state['stages']
