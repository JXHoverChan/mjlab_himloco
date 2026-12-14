"""CPU-only tests for a one-variable, same-parent task-sampling experiment."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import hashlib
import json

import pytest
import torch

from src.experiment_control.him_sampling_ablation import (
    uniform_sampling_state, migrate_sampling_checkpoint, sampling_training_command,
    validate_ablation_bounds, verify_sampling_checkpoint,
)
from src.tasks.velocity.mdp.lp_acrl import LearningProgressSampler, LpAcrlConfig


def ready_sampler():
    cfg = LpAcrlConfig(levels=2, window_size=2, temperature=.1, use_epte_sp=True)
    s = LearningProgressSampler(cfg, context={'physical_model': 'identical'})
    n = len(s.tasks)
    s.submit(torch.arange(n).repeat_interleave(4), torch.ones(n*4))
    s.submit(torch.tensor([0, 0, 1]), torch.tensor([0., 0., .25]))
    assert s.ready and not torch.equal(s.probabilities, torch.full_like(s.probabilities, 1/n))
    return s


def test_only_sampling_contract_and_probabilities_change_not_windows_or_rng():
    s = ready_sampler(); before = s.state_dict(); out = uniform_sampling_state(before)
    assert out['contract']['cfg'] == {**before['contract']['cfg'], 'sampling': 'uniform'}
    assert out['contract']['context'] == before['contract']['context']
    for key in before:
        if key in ('contract', 'contract_sha256', 'probabilities'): continue
        if isinstance(before[key], torch.Tensor): assert torch.equal(before[key], out[key])
        else: assert before[key] == out[key]
    assert torch.equal(s.state_dict()['probabilities'], before['probabilities'])
    restored = LearningProgressSampler(replace(s.cfg, sampling='uniform'), context=s.contract['context'])
    restored.load_state_dict(out)
    assert restored.clock == s.clock and restored.ready
    assert torch.equal(restored.probabilities, torch.full_like(s.probabilities, 1/len(s.tasks)))


@pytest.mark.parametrize('fault', ['digest', 'score_units', 'already_uniform', 'counts', 'rng'])
def test_migration_does_not_accept_broken_or_wrong_parent(fault):
    state = ready_sampler().state_dict()
    if fault == 'digest': state['contract_sha256'] = 'broken'
    elif fault == 'score_units': state['contract']['cfg']['use_epte_sp'] = False
    elif fault == 'already_uniform': state = uniform_sampling_state(state)
    elif fault == 'counts': state['samples'][0] += 1
    elif fault == 'rng': state['rng'] = torch.tensor([0], dtype=torch.uint8)
    with pytest.raises(ValueError): uniform_sampling_state(state)


def test_real_serialized_migration_preserves_all_learned_state_and_counts(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    p = {'actor_state_dict': {'w': torch.tensor([1., 2.])},
         'ppo_optimizer_state_dict': {'state': {0: {'step': torch.tensor(640040.)}}},
         'completed_learning_iterations': 16001, 'iter': 16000,
         'infos': {'lp_acrl': ready_sampler().state_dict(), 'original_other_info': 'preserved'}}
    parent = tmp_path/'parent.pt'; torch.save(p, parent)
    digest = hashlib.sha256(parent.read_bytes()).hexdigest()
    output = tmp_path/'model_16000.pt'; receipt = tmp_path/'migration.json'
    r = migrate_sampling_checkpoint(parent, digest, output, receipt, version='3.0')
    v = verify_sampling_checkpoint(parent, output, r)
    assert v['learned_state_preserved'] and v['score_windows_and_rng_preserved']
    assert r['cuda_initialized'] is False
    assert torch.load(output, weights_only=False)['iter'] == 16000
    with pytest.raises(FileExistsError): migrate_sampling_checkpoint(parent, digest, output, receipt, version='3.0')
    bad = torch.load(output, weights_only=False); bad['actor_state_dict']['w'][0] = 8.; torch.save(bad, output)
    with pytest.raises(ValueError): verify_sampling_checkpoint(parent, output, r)


@pytest.mark.parametrize('fault', ['actor', 'optimizer', 'successful_updates', 'window', 'rng', 'other_info'])
def test_recomputed_migration_rejects_changes_even_if_output_hash_is_reissued(tmp_path, monkeypatch, fault):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    p = {'actor_state_dict': {'w': torch.tensor([1.])}, 'ppo_optimizer_state_dict': {'step': 10},
         'iter': 16000, 'completed_learning_iterations': 16001,
         'infos': {'lp_acrl': ready_sampler().state_dict(), 'other': 'original'}}
    parent = tmp_path/'p.pt'; torch.save(p, parent)
    output, receipt = tmp_path/'q.pt', tmp_path/'r.json'
    r = migrate_sampling_checkpoint(parent, hashlib.sha256(parent.read_bytes()).hexdigest(), output, receipt, version='3.0')
    bad = torch.load(output, weights_only=False)
    if fault == 'actor': bad['actor_state_dict']['w'] += 1
    elif fault == 'optimizer': bad['ppo_optimizer_state_dict']['step'] += 1
    elif fault == 'successful_updates': bad['iter'] += 1
    elif fault == 'window': bad['infos']['lp_acrl']['previous_mean'][0] += 1
    elif fault == 'rng': bad['infos']['lp_acrl']['rng'] = torch.Generator().manual_seed(17).get_state()
    elif fault == 'other_info': bad['infos']['other'] = 'modified'
    torch.save(bad, output); r['output_checkpoint_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
    with pytest.raises(ValueError): verify_sampling_checkpoint(parent, output, r)


def test_command_changes_exactly_one_option_and_keeps_training_scale():
    kwargs = dict(python='python', root='/r', stage='/stage', target=18001, name='same', num_envs=16384,
                  seed=42, checkpoint='/parent/model_16000.pt')
    a = sampling_training_command(**kwargs, sampling='adaptive')
    u = sampling_training_command(**kwargs, sampling='uniform')
    assert len(a) == len(u)
    assert [(x, y) for x, y in zip(a, u) if x != y] == [('adaptive', 'uniform')]
    for key, value in {'--env.scene.num-envs':'16384', '--agent.num-steps-per-env':'24',
                       '--agent.algorithm.num-learning-epochs':'5', '--agent.algorithm.num-mini-batches':'8',
                       '--enable-nan-guard':'True', '--agent.logger':'tensorboard'}.items():
        assert a[a.index(key)+1] == u[u.index(key)+1] == value
    with pytest.raises(ValueError): sampling_training_command(**kwargs, sampling='hybrid')


@pytest.mark.parametrize('start,target,hours,remaining,candidates,ok', [
    (16001,18001,9.,13.,5,True), (16001,19001,9.,13.,5,False),
    (16001,18001,9.,8.9,5,False), (16001,18001,float('inf'),13.,5,False),
    (16001,18001,9.,13.,8,False), (True,2001,9.,13.,5,False),
    (29001,31001,9.,13.,5,False), (16001,18001,-1.,13.,5,False)])
def test_pair_budget_update_and_candidate_caps(start,target,hours,remaining,candidates,ok):
    kwargs=dict(start=start,target=target,max_wall_hours=hours,remaining_gpu_hours=remaining,
                candidate_count=candidates,candidate_cap=8)
    if ok: validate_ablation_bounds(**kwargs)
    else:
        with pytest.raises(ValueError): validate_ablation_bounds(**kwargs)


def test_actual_migration_cli_dispatches_without_gpu(tmp_path, monkeypatch, capsys):
    from scripts.run_him_sampling_ablation import main
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    parent, output, receipt = [tmp_path/x for x in ('p.pt','model_16000.pt','r.json')]
    torch.save({'iter':16000,'completed_learning_iterations':16001,
                'infos':{'lp_acrl':ready_sampler().state_dict()},'weights':torch.tensor([3.])}, parent)
    main(['migrate','--parent',str(parent),'--parent-sha256',hashlib.sha256(parent.read_bytes()).hexdigest(),
          '--output',str(output),'--receipt',str(receipt)])
    assert json.loads(capsys.readouterr().out)['status'] == 'passed'
    assert verify_sampling_checkpoint(parent,output,json.loads(receipt.read_text()))['status'] == 'passed'


def sampling_review_fixture(tmp_path):
    from scripts.continue_blind_locomotion_campaign import digest
    from src.experiment_control.him_interface_recipe import VERSION
    old, new = tmp_path/'2.17', tmp_path/VERSION;old.mkdir();new.mkdir()
    label = 'src/experiment_control/him_interface_recipe.py'
    for root,version in [(old,'2.17'),(new,VERSION)]:
        (root/label).parent.mkdir(parents=True);(root/label).write_text(f"VERSION = '{version}'\n")
        (root/'numeric.py').write_text('numerical source unchanged')
    from scripts.run_him_sampling_ablation import ADDITIONS
    for relative in ADDITIONS:
        p=new/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('reviewed addition')
    parent_ck=old/'model_16000.pt';parent_ck.write_bytes(b'synthetic identity fixture, not weights')
    previous=dict(version='2.17',status='needs_diagnosis',stage='posture_admission_review',source_root=str(old),
        driver_pid=111,child_pid=None,completed_updates=16001,seed=42,selected_num_envs=16384,
        checkpoint=str(parent_ck),preflight_complete=True,startup_verified=True,
        posture_assessments={'16001':dict(assessment_schema='original-backend-nominal-posture-v2-onset',
            accepted=True,accepted_runs=28,total_runs=28)})
    verified=dict(status='passed',completed_updates=16001,checkpoint_sha256=digest(parent_ck),
        all_28_raw_posture_recomputed_exactly=True,runtime_and_dependency_verified=True,
        tracking_conditions=18,tracking_trials=9216)
    def write(name,value):
        p=tmp_path/name;p.write_text(json.dumps(value));return str(p)
    parent=dict(schema='reviewed-blind-continuation-v1',decision='continue_unchanged_configuration',
        version='2.17',reward_profile='paper_aligned',source_root=str(old),completed_updates=16001,
        seed=42,num_envs=16384,milestones=[18001],configuration_id='already_charged',
        checkpoint=str(parent_ck),checkpoint_sha256=digest(parent_ck),max_wall_hours=9.,
        independent_cpu_verification=verified)
    for name,value in [('previous_state',previous),('previous_source_manifest',{x:digest(old/x) for x in [label,'numeric.py']}),
        ('posture_reference',{}),('initial_state_proof',{}),('tracking_assessment',{}),('cpu_verification_receipt',verified)]:
        parent[name]=write(name+'.json',value)
    parent['artifacts_sha256']={str(parent_ck):digest(parent_ck),**{parent[k]:digest(parent[k]) for k in
        ['previous_state','previous_source_manifest','posture_reference','initial_state_proof','tracking_assessment','cpu_verification_receipt']}}
    contract={'limits':{'server_gpu_hours':120,'major_candidate_training_configurations':8}}
    parent['contract']=write('contract.json',contract);parent['contract_sha256']=digest(parent['contract'])
    parent['ledger']=write('ledger.json',dict(contract_sha256=parent['contract_sha256'],limit_gpu_seconds=120*3600,
        consumed_gpu_seconds=106*3600,jobs=[],candidate_configurations=['already_charged']))
    review=dict(schema='reviewed-him-sampling-ablation-v1',version=VERSION,source_root=str(new),
        arms=['adaptive','uniform'],only_training_intervention='env.lp_acrl.sampling',
        max_wall_hours=9.,uniform_configuration_id=f'{VERSION}-uniform-epte-sampling-env16384-mb8',parent_review=parent,
        additional_source_sha256={x:digest(new/x) for x in ADDITIONS})
    return review,new


def test_real_preflight_accepts_exact_source_closure_and_original_budget(tmp_path):
    from scripts.run_him_sampling_ablation import validate_sampling_review
    review,root=sampling_review_fixture(tmp_path)
    parent,previous,target=validate_sampling_review(review,root,process_alive=lambda p:False)
    assert target-parent['completed_updates']==2000 and previous['version']=='2.17'


@pytest.mark.parametrize('fault',['live_parent','changed_numeric','changed_recipe','changed_addition','missing_addition',
    'changed_parent_weights','partial_assessment','different_arms','different_intervention','budget','unsettled_job','candidate_cap'])
def test_real_preflight_rejects_gate_bypasses(tmp_path,fault):
    from scripts.run_him_sampling_ablation import validate_sampling_review
    review,root=sampling_review_fixture(tmp_path);parent=review['parent_review']
    alive=lambda p:False
    if fault=='live_parent': alive=lambda p:True
    elif fault=='changed_numeric': (root/'numeric.py').write_text('changed')
    elif fault=='changed_recipe': (root/'src/experiment_control/him_interface_recipe.py').write_text("VERSION = '3.0'\nACTION_CLIP = 10\n")
    elif fault=='changed_addition': (root/'scripts/run_him_sampling_ablation.py').write_text('changed')
    elif fault=='missing_addition': review['additional_source_sha256'].pop('scripts/run_him_sampling_ablation.py')
    elif fault=='changed_parent_weights': Path(parent['checkpoint']).write_bytes(b'modified')
    elif fault=='partial_assessment': parent['independent_cpu_verification']['tracking_trials']=100
    elif fault=='different_arms': review['arms']=['uniform']
    elif fault=='different_intervention': review['only_training_intervention']='reward'
    elif fault in ['budget','unsettled_job','candidate_cap']:
        p=Path(parent['ledger']);d=json.loads(p.read_text())
        if fault=='budget':d['consumed_gpu_seconds']=115*3600
        elif fault=='unsettled_job':d['jobs']=[{'status':'running'}]
        else:d['candidate_configurations']=['already_charged']+list('1234567')
        p.write_text(json.dumps(d))
    with pytest.raises(ValueError):validate_sampling_review(review,root,process_alive=alive)


def test_actual_pair_dispatch_freezes_diagnostic_sources_and_bills_one_candidate(tmp_path, monkeypatch):
    """Exercise both real controller arms with subprocess/simulation boundaries stubbed."""
    from scripts import run_him_sampling_ablation as tool
    from scripts import run_blind_locomotion_campaign as driver
    from scripts import run_lp_acrl_cycle as cycle
    from src.experiment_control import server_runtime
    review, root = sampling_review_fixture(tmp_path)
    p = review['parent_review'];previous=json.loads(Path(p['previous_state']).read_text())
    torch.save({'iter':16000,'completed_learning_iterations':16001,
        'infos':{'lp_acrl':ready_sampler().state_dict()},'weights':torch.tensor([2.])},p['checkpoint'])
    p['checkpoint_sha256']=hashlib.sha256(Path(p['checkpoint']).read_bytes()).hexdigest()
    posture={'num_envs':16384,'admitted_num_envs':[16384],'immutable_artifacts_sha256':{},
             'cpu_reference_directory':'/synthetic-reference'}
    Path(p['posture_reference']).write_text(json.dumps(posture))
    p.update(baseline='/synthetic-baseline',reference='/synthetic-reference')
    # These stand in for inherited files which are not in the base no-posture inventory.
    inherited=json.loads(Path(p['previous_source_manifest']).read_text())
    for name in ['scripts/diagnose_flat_posture.py','scripts/run_posture_backend_probe.py','sim2sim/snapshot.py']:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('unchanged diagnostic')
        inherited[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    Path(p['previous_source_manifest']).write_text(json.dumps(inherited))
    review_path=tmp_path/'review.json';review_path.write_text(json.dumps(review))
    monkeypatch.setattr(tool,'ROOT',root)
    monkeypatch.setattr(tool,'validate_sampling_review',lambda *a,**k:(p,previous,18001))
    monkeypatch.setattr(server_runtime,'require_server_workspace',lambda root:root)
    monkeypatch.setattr(server_runtime,'GPU_LOCK',tmp_path/'gpu.lock')
    monkeypatch.setattr(cycle,'validate_runtime_provenance',lambda value:None)
    monkeypatch.setattr(driver.Campaign,'guard',lambda self:None)
    monkeypatch.setattr(driver.Campaign,'validate_cli_contract',lambda self:None)
    def initialize(self):
        self.ledger=json.loads(Path(p['ledger']).read_text());self.owns_ledger=True
        self.output.mkdir(parents=True);self.owns_output=True;self.fingerprints={}
        self.contract={};self.contract_sha=p['contract_sha256']
        (self.output/'plan.json').write_text('{}')
    monkeypatch.setattr(driver.Campaign,'initialize',initialize)
    calls=[]
    def run(self,stage,command,**kwargs):
        if stage=='prepare_uniform_parent':
            def arg(flag):return command[command.index(flag)+1]
            monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
            migrate_sampling_checkpoint(arg('--parent'),arg('--parent-sha256'),arg('--output'),arg('--receipt'),version=review['version'])
        elif stage=='train_18001':
            def arg(flag):return command[command.index(flag)+1]
            mode=arg('--env.lp-acrl.sampling');calls.append(('train',mode))
            run_dir=self.output/'synthetic_run';(run_dir/'params').mkdir(parents=True)
            ck=run_dir/'model_18000.pt';ck.write_bytes(b'completed synthetic checkpoint')
            (run_dir/'params/runtime_rank0.json').write_text('{}')
            (run_dir/'params/resume.json').write_text(json.dumps(dict(checkpoint_sha256=hashlib.sha256(Path(arg('--checkpoint-file')).read_bytes()).hexdigest(),completed_iterations=16001,total_iterations=18001,physical_state_restored=False)))
            (run_dir/'checkpoint_complete.json').write_text(json.dumps(dict(completed_updates=18001,sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),nan_guard_enabled=True,guard_class='TrainingNanGuard')))
            (self.output/'train_18001/run_directory.json').write_text(json.dumps({'run_dir':str(run_dir)}))
    monkeypatch.setattr(driver.Campaign,'run',run)
    def benchmark(self,target,checkpoint,seed,**kwargs):
        calls.append(('assessment',self.mode,seed))
        manifest=json.loads((self.output/'source_hashes.json').read_text())
        assert set(inherited) <= manifest.keys()  # catches diagnostic membership regressions
        self.state.setdefault('posture_assessments',{})['18001']={'accepted':True,'total_runs':28}
        return {'evaluation_seed':seed,'macro':{'linear_error':{'error':.13}},'directory':'synthetic'}
    monkeypatch.setattr(driver.Campaign,'benchmark',benchmark)
    output=tmp_path/'pair'
    tool.main(['run','--review',str(review_path),'--output-dir',str(output)])
    state=json.loads((output/'state.json').read_text())
    assert state['status']=='needs_diagnosis' and state['stage']=='sampling_ablation_review'
    assert [x for x in calls if x[0]=='train']==[('train','adaptive'),('train','uniform')]
    assert len([x for x in calls if x[0]=='assessment'])==4
    ledger=json.loads(Path(p['ledger']).read_text())
    assert ledger['candidate_configurations']==['already_charged',review['uniform_configuration_id']]
    assert state['completed_updates']==18001 and state['training_continuation_admitted'] is False
