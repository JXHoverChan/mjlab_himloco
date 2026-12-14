"""The scheduler must advance without an approval queue and stop on invalid evidence."""
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_lp_acrl_cycle as cycle


def metrics(xy=.3,yaw=.08,survival=.96,epte=.3):
  return {'metrics':dict(xy=xy,yaw=yaw,survival=survival,epte=epte),'target_met':False}


def test_goals_require_every_metric_and_not_just_raw_tracking_error():
  a=metrics()
  b=metrics(xy=.31,yaw=.09,survival=.95,epte=.31)
  assert cycle.assessment(a,b)['decision']=='needs_diagnosis'
  b=metrics(xy=.29,yaw=.07,survival=.90,epte=.32)
  # Mixed result must be reported, not silently called success or Pareto collapse.
  assert cycle.assessment(a,b)['decision']=='continue'
  assert not b['target_met']


@pytest.mark.parametrize('total,stages',[(10002,[]),(10001,[5401,2001]),(10001,[2001,2001]),(10001,[10001]),(0,[])])
def test_budget_and_stage_order_are_hard_limits(total,stages):
  with pytest.raises(ValueError):cycle.stage_targets(total,stages)


def test_commands_never_use_legacy_checkpoint_on_fresh_stage(tmp_path):
  fresh=cycle.training_command('server-python',tmp_path,2001,'clean')
  assert fresh[fresh.index('--total-iterations')+1]=='2001'
  assert fresh[fresh.index('--agent.resume')+1]=='False'
  assert '--checkpoint-file' not in fresh
  assert fresh[fresh.index('--env.lp-acrl.patch-size')+1]=='128'
  assert fresh[fresh.index('--agent.logger')+1]=='tensorboard'
  resumed=cycle.training_command('server-python',tmp_path,10001,'clean',Path('/model_5400.pt'))
  assert resumed[resumed.index('--checkpoint-file')+1]=='/model_5400.pt'
  assert resumed[resumed.index('--total-iterations')+1]=='10001'


@pytest.fixture
def fake_cycle(tmp_path,monkeypatch):
  monkeypatch.setattr(cycle,'ROOT',tmp_path)
  cfg=tmp_path/'mujoco_warp.runtime.local.json'
  backend=tmp_path/'isolated_backend'
  source=backend/'mujoco_warp/_src';source.mkdir(parents=True)
  expected={}
  for name in ('convex','gjk','hfield'):
    payload=(name+'_test_fixture').encode()
    (source/f'collision_{name}.py').write_bytes(payload)
    expected[f'collision_{name}_sha256']=hashlib.sha256(payload).hexdigest()
  monkeypatch.setattr(cycle,'EXPECTED_RUNTIME',expected,raising=False)
  monkeypatch.setattr(cycle,'EXPECTED_COLLISION',expected['collision_convex_sha256'])
  cfg.write_text(json.dumps({'package_root':str(backend),**expected}))
  monkeypatch.setattr(cycle,'source_paths',lambda:[cfg])
  args=SimpleNamespace(output_dir=tmp_path/'cycle',total=3,milestones=[1,2],
          max_wall_hours=36,run_name='clean',baseline=tmp_path/'baseline',reference=tmp_path/'reference',
          num_envs=6144,terrain_representation='atlas',terrain_validation_result=None)
  for directory in (args.baseline,args.reference):
    directory.mkdir();(directory/'runtime.json').write_text(cfg.read_text())
  obj=cycle.Cycle(args)
  monkeypatch.setattr(obj,'guard',lambda **kw:None)
  calls=[]
  def run(stage,command,output,**kw):
    calls.append((stage,command))
    if stage.startswith('train_'):
      directory=output.parent/'run';(directory/'params').mkdir(parents=True)
      (directory/'params/runtime_rank0.json').write_text(cfg.read_text())
      (output.parent/'run_directory.json').write_text(json.dumps({'run_dir':str(directory)}))
    if stage.startswith('benchmark_'):
      target=Path(command[command.index('--output-dir')+1]);target.mkdir()
      (target/'runtime.json').write_text(cfg.read_text())
  monkeypatch.setattr(obj,'run',run)
  monkeypatch.setattr(cycle,'summary',lambda directory:metrics())
  return obj,calls


def test_successful_verification_flows_directly_to_next_training(fake_cycle):
  obj,calls=fake_cycle
  obj.execute()
  names=[name for name,_ in calls]
  assert names.index('verify_1')<names.index('train_2')
  assert names.index('compare_reference_1')<names.index('train_2')
  assert names.index('verify_2')<names.index('train_3')
  assert obj.state['completed_updates']==3
  assert obj.state['status']=='complete_budget_exhausted'
  assert len(obj.state['stages'])==3


def test_invalid_verification_never_runs_next_training(fake_cycle,monkeypatch):
  obj,calls=fake_cycle
  original=obj.run
  def fail(stage,*a,**kw):
    if stage=='verify_1':raise ValueError('invalid evidence')
    return original(stage,*a,**kw)
  monkeypatch.setattr(obj,'run',fail)
  with pytest.raises(ValueError,match='invalid evidence'):obj.execute()
  assert 'train_2' not in [name for name,_ in calls]


def test_dominated_stage_stops_for_diagnosis_not_automatic_retuning(fake_cycle,monkeypatch):
  obj,calls=fake_cycle
  outcomes=iter([metrics(),metrics(xy=.4,yaw=.1,survival=.9,epte=.4)])
  monkeypatch.setattr(cycle,'summary',lambda p:next(outcomes))
  obj.execute()
  assert obj.state['status']=='needs_diagnosis'
  assert obj.state['completed_updates']==2
  assert 'train_3' not in [name for name,_ in calls]


def test_existing_output_is_never_owned_or_overwritten(fake_cycle):
  obj,_=fake_cycle
  obj.output.mkdir();state=obj.output/'state.json';state.write_text('original')
  with pytest.raises(FileExistsError):obj.execute()
  assert not obj.owns_output
  assert state.read_text()=='original'


def test_resume_targets_only_schedule_unfinished_updates():
  assert cycle.continuation_targets(10001, [2001, 5401], 6601) == [10001]
  assert cycle.continuation_targets(10001, [2001, 5401], 2001) == [5401, 10001]
  with pytest.raises(ValueError, match='already reached'):
    cycle.continuation_targets(10001, [], 10001)
  with pytest.raises(ValueError):
    cycle.continuation_targets(10001, [], True)


def test_resume_uses_verified_checkpoint_and_does_not_start_from_zero(fake_cycle, monkeypatch):
  obj, calls = fake_cycle
  checkpoint = obj.output.parent/'model_1.pt'
  checkpoint.write_bytes(b'validated checkpoint fixture')
  initial_benchmark = obj.output.parent/'initial_benchmark'
  initial_benchmark.mkdir();(initial_benchmark/'runtime.json').write_text((obj.output.parent/'mujoco_warp.runtime.local.json').read_text())
  (initial_benchmark/'manifest.json').write_text(json.dumps({'checkpoint': {'sha256':cycle.sha(checkpoint)}}))
  obj.args.initial_checkpoint = checkpoint
  obj.args.initial_completed_updates = 2
  obj.args.initial_benchmark = initial_benchmark
  obj.execute()
  names = [name for name, _ in calls]
  assert 'initial_checkpoint_2' in names
  assert 'preflight_resume' in names
  assert 'train_1' not in names and 'train_2' not in names
  command = next(cmd for name, cmd in calls if name == 'train_3')
  assert command[command.index('--checkpoint-file')+1] == str(checkpoint)
  assert obj.state['completed_updates'] == 3
  plan = json.loads((obj.output/'plan.json').read_text())
  assert plan['start'] == 'checkpoint' and plan['remaining_update_budget'] == 1
  assert obj.state['status'] == 'complete_budget_exhausted'


def test_resume_evaluation_must_refer_to_the_exact_initial_checkpoint(fake_cycle):
  obj,calls=fake_cycle
  checkpoint=obj.output.parent/'model_1.pt';checkpoint.write_bytes(b'validated checkpoint fixture')
  initial_benchmark=obj.output.parent/'initial_benchmark';initial_benchmark.mkdir();(initial_benchmark/'runtime.json').write_text((obj.output.parent/'mujoco_warp.runtime.local.json').read_text())
  (initial_benchmark/'manifest.json').write_text(json.dumps({'checkpoint':{'sha256':'different checkpoint'}}))
  obj.args.initial_checkpoint=checkpoint;obj.args.initial_completed_updates=2;obj.args.initial_benchmark=initial_benchmark
  with pytest.raises(ValueError,match='initial checkpoint'):
    obj.execute()
  assert not any(name.startswith('train_') for name,_ in calls)


def test_uncheckpointed_update_cost_is_charged_to_the_original_execution_cap(fake_cycle):
  obj,calls=fake_cycle
  obj.args.total=5;obj.args.milestones=[1,2]
  checkpoint=obj.output.parent/'model_1.pt';checkpoint.write_bytes(b'validated checkpoint fixture')
  initial_benchmark=obj.output.parent/'initial_benchmark';initial_benchmark.mkdir();(initial_benchmark/'runtime.json').write_text((obj.output.parent/'mujoco_warp.runtime.local.json').read_text())
  (initial_benchmark/'manifest.json').write_text(json.dumps({'checkpoint':{'sha256':cycle.sha(checkpoint)}}))
  obj.args.initial_checkpoint=checkpoint;obj.args.initial_completed_updates=2;obj.args.initial_benchmark=initial_benchmark
  obj.args.uncheckpointed_updates_upper_bound=1
  obj.execute()
  commands=[command for name,command in calls if name.startswith('train_')]
  assert len(commands)==1
  assert commands[0][commands[0].index('--total-iterations')+1]=='4'
  assert obj.state['completed_updates']==4  # Never fake the optimizer/checkpoint label.
  assert obj.state['execution_updates_upper_bound']==5
  assert obj.state['total_update_cap']==5
  plan=json.loads((obj.output/'plan.json').read_text())
  assert plan['uncheckpointed_updates_upper_bound']==1
  assert plan['final_learner_update_count']==4
  assert plan['remaining_update_budget']==2
  assert obj.state['status']=='complete_budget_exhausted'


@pytest.mark.parametrize('debit',[-1,True,3])
def test_invalid_execution_debit_cannot_create_or_expand_a_training_budget(fake_cycle,debit):
  obj,_=fake_cycle
  obj.args.uncheckpointed_updates_upper_bound=debit
  with pytest.raises(ValueError):obj.execute()


def test_workspace_runtime_pin_includes_convex_gjk_and_heightfield():
  assert cycle.EXPECTED_RUNTIME == {
    'collision_convex_sha256': '2c04e395dd634f707caf78c761051e4158bda9299d923b48876c1d040097b314',
    'collision_gjk_sha256': '82e719593331e6ef01c0cf04ec89254c0a4fc6d76ebcc64c6f604cd3a7899f56',
    'collision_hfield_sha256': '7e8c930b2adbda4353c4955fbab01b3f7d76e7af4e7a01aff6c09ef4410c8270'}


@pytest.mark.parametrize('field', ['collision_convex_sha256', 'collision_gjk_sha256', 'collision_hfield_sha256'])
def test_cycle_rejects_missing_or_different_actual_runtime_component(field):
  valid = dict(cycle.EXPECTED_RUNTIME)
  assert cycle.validate_runtime_provenance(valid) == cycle.EXPECTED_RUNTIME
  for invalid in [{k:v for k,v in valid.items() if k != field}, {**valid, field:'0'*64}]:
    with pytest.raises(RuntimeError, match=field):
      cycle.validate_runtime_provenance(invalid)


def test_reference_backend_mismatch_stops_before_first_training(fake_cycle):
  obj,calls=fake_cycle
  p=obj.args.reference/'runtime.json';record=json.loads(p.read_text())
  record['collision_hfield_sha256']='0'*64;p.write_text(json.dumps(record))
  with pytest.raises(RuntimeError,match='collision_hfield_sha256'):
    obj.execute()
  assert not any(name.startswith('train_') for name,_ in calls)


def test_runtime_source_drift_is_checked_during_the_running_cycle(fake_cycle):
  obj,_=fake_cycle
  obj.fingerprints={}
  cycle.Cycle.guard(obj)
  cfg=json.loads((obj.output.parent/'mujoco_warp.runtime.local.json').read_text())
  p=Path(cfg['package_root'])/'mujoco_warp/_src/collision_hfield.py'
  p.write_bytes(b'tampered')
  with pytest.raises(RuntimeError,match='collision_hfield_sha256'):
    cycle.Cycle.guard(obj)


def test_capacity_selected_batch_is_explicit_in_every_training_command(tmp_path):
  command=cycle.training_command('server-python',tmp_path,2001,'bank-clean',
                                 num_envs=12288,terrain_representation='bank')
  assert command[command.index('--env.scene.num-envs')+1]=='12288'
  assert command[command.index('--env.lp-acrl.terrain-representation')+1]=='bank'
  assert command[command.index('--enable-nan-guard')+1]=='True'
  assert command[command.index('--agent.resume')+1]=='False'
  legacy=cycle.training_command('server-python',tmp_path,2001,'legacy')
  assert legacy[legacy.index('--env.lp-acrl.terrain-representation')+1]=='atlas'


@pytest.mark.parametrize('num_envs',[0,-1,True,1.5])
def test_invalid_resource_counts_are_rejected_before_training(tmp_path,num_envs):
  with pytest.raises(ValueError,match='environment'):
    cycle.training_command('server-python',tmp_path,2001,'invalid',num_envs=num_envs)


def test_bank_cycle_requires_the_existing_geometry_gate(fake_cycle):
  obj,calls=fake_cycle
  obj.args.terrain_representation='bank'
  with pytest.raises(ValueError,match='correctness'):
    obj.execute()
  assert not any(name.startswith('train_') for name,_ in calls)


def test_bank_cycle_propagates_resource_choice_after_validation(fake_cycle,monkeypatch):
  from scripts import benchmark_lp_capacity as capacity
  obj,calls=fake_cycle
  proof=obj.output.parent/'geometry_gate.json';proof.write_text('{"status":"passed"}')
  obj.args.num_envs=12288;obj.args.terrain_representation='bank'
  obj.args.terrain_validation_result=proof
  checked=[]
  def gate(path,patch_size):
    checked.append((Path(path),patch_size))
    return {'status':'passed','source_sha256':{'fixture.py':'fixture'}}
  monkeypatch.setattr(capacity,'validate_gate',gate)
  obj.execute()
  assert checked==[(proof,128.)]
  commands=[c for name,c in calls if name.startswith('train_')]
  assert commands
  assert all(c[c.index('--env.scene.num-envs')+1]=='12288' for c in commands)
  assert all(c[c.index('--env.lp-acrl.terrain-representation')+1]=='bank' for c in commands)
  plan=json.loads((obj.output/'plan.json').read_text())
  assert plan['num_envs']==12288 and plan['terrain_representation']=='bank'
  assert plan['terrain_validation']['sha256']==cycle.sha(proof)


def test_planar_v3_recipe_has_explicit_faithful_return_and_batch(tmp_path):
  command=cycle.training_command('server',tmp_path,501,'v16',num_envs=12288,
                                 terrain_representation='bank',recipe='planar_v3')
  expected={'--reward-profile':'planar_v3','--env.lp-acrl.use-epte-sp':'False',
            '--env.lp-acrl.initial-state-profile':'terrain_poses_v1',
            '--agent.algorithm.num-mini-batches':'8','--env.lp-acrl.temperature':'0.1'}
  for key,value in expected.items():
    assert command[command.index(key)+1]==value
  assert command[command.index('--agent.resume')+1]=='False'


def test_optimizer_validation_uses_explicit_batch_recipe(tmp_path):
  import torch
  checkpoint=tmp_path/'model_1.pt'
  torch.save({'completed_learning_iterations':2,'iter':1,
              'ppo_optimizer_state_dict':{'state':{0:{'step':torch.tensor(80.)}}},
              'infos':{'env_state':{'common_step_counter':48},'lp_acrl':{}}},checkpoint)
  assert cycle.validate_checkpoint(checkpoint,2,mini_batches=8)['ppo_optimizer_steps']==[80.]
  with pytest.raises(ValueError):cycle.validate_checkpoint(checkpoint,2,mini_batches=4)


def test_active_goal_can_receive_events_without_overwriting_explicit_pause():
  from scripts import watch_lp_acrl_goal as watcher
  goal={'status':'active','objective':'test'}
  signature=__import__('hashlib').sha256(b'test').hexdigest()
  assert watcher.may_resume(goal,signature,active_goal_events=True)[0]
  assert not watcher.may_resume({**goal,'status':'paused'},signature,active_goal_events=True)[0]


def test_planar_recipe_sets_the_same_explicit_terrain_seed_as_admission(tmp_path):
  command=cycle.training_command('server',tmp_path,101,'seed-proof',num_envs=12288,
                                 terrain_representation='bank',recipe='planar_v3')
  field='--env.scene.terrain.terrain-generator.seed'
  assert field in command
  assert command[command.index(field)+1]=='42'
  # Preserve the legacy recipe rather than silently changing old maps.
  assert field not in cycle.training_command('server',tmp_path,101,'legacy')


def test_initial_state_proof_accepts_lossless_json_sequence_roundtrip(tmp_path):
  import torch
  signature={'profile':'terrain_poses_v1','extent':4.,'samples':256,'seed':20261110,
             'clearance':(0.,0.),'code_sha256':'c'*64,'model_sha256':'m'*64,
             'bank':'b'*64,'key':'k'*64,'content_sha256':'d'*64,
             'nonflat_native_probe_fraction_by_resource':[[0.,.5]],'max_initial_penetration_m':0.}
  checkpoint=tmp_path/'model_1.pt'
  torch.save({'completed_learning_iterations':2,'iter':1,
              'ppo_optimizer_state_dict':{'state':{0:{'step':torch.tensor(80.)}}},
              'infos':{'env_state':{'common_step_counter':48},'lp_acrl':{'contract':{
                'cfg':{'initial_state_profile':'terrain_poses_v1','use_epte_sp':False},
                'context':{'initial_states':signature}}}}},checkpoint)
  proof=tmp_path/'proof.json';proof.write_text(json.dumps({'initial_states':signature}))
  result=cycle.validate_checkpoint(checkpoint,2,mini_batches=8,initial_state_proof=proof)
  assert result['ppo_optimizer_steps']==[80.]
  proof.write_text(json.dumps({'initial_states':signature,'terminations':{'body_ground_contact':{}}}))
  with pytest.raises(ValueError,match='failure contract differs'):
    cycle.validate_checkpoint(checkpoint,2,mini_batches=8,initial_state_proof=proof)
  # JSON roundtrip equivalence must NOT relax any authored-geometry identity.
  for key in ('code_sha256','model_sha256','bank','key','content_sha256','seed','extent','clearance'):
    wrong=json.loads(json.dumps(signature))
    wrong[key]='changed identity'
    proof.write_text(json.dumps({'initial_states':wrong}))
    with pytest.raises(ValueError,match='reproducible'):
      cycle.validate_checkpoint(checkpoint,2,mini_batches=8,initial_state_proof=proof)


@pytest.mark.parametrize('convex', [
  'b7b0c0a63b84419196634405e414a7d4bc4678cb608bb579b3779b1f8bcfbd3f',
  'c8551a788bb016aa1034eae6df9296a1cf21f3a5afad403df995085a37037891',
])
def test_workspace_release_does_not_silently_accept_parent_or_failed_backend(convex):
  parent={**cycle.EXPECTED_RUNTIME,'collision_convex_sha256': convex}
  with pytest.raises(RuntimeError,match='collision_convex_sha256'):
    cycle.validate_runtime_provenance(parent)
