"""Server-only, bounded LP-ACRL train/evaluate/verify/continue cycle.

No algorithm parameters are tuned automatically. Invalid evidence or a fully
Pareto-dominated stage stops the cycle for diagnosis; it never silently retries,
rolls back, changes terrain, or drops environments. Commands and state are durable.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
# Pinned PR1613 + PR1848 surface backend with admitted execution-lane CCD
# workspace. This release accepts only these exact bytes, not a backend whitelist.
EXPECTED_RUNTIME = {
  'collision_convex_sha256': '2c04e395dd634f707caf78c761051e4158bda9299d923b48876c1d040097b314',
  'collision_gjk_sha256': '82e719593331e6ef01c0cf04ec89254c0a4fc6d76ebcc64c6f604cd3a7899f56',
  'collision_hfield_sha256': '7e8c930b2adbda4353c4955fbab01b3f7d76e7af4e7a01aff6c09ef4410c8270',
}
EXPECTED_COLLISION = EXPECTED_RUNTIME['collision_convex_sha256']
TARGETS = {'xy': .24, 'yaw': .07, 'survival': .985, 'epte': .255}
MAX_TOTAL = 10001
RECIPES = {
  'legacy': {'reward_profile':'baseline_v2', 'use_epte_sp':True,
             'initial_state_profile':'center', 'mini_batches':4, 'epochs':5, 'rollout_steps':24},
  'planar_v3': {'reward_profile':'planar_v3', 'use_epte_sp':False,
                'initial_state_profile':'terrain_poses_v1', 'mini_batches':8, 'epochs':5, 'rollout_steps':24},
}



def now():
  return datetime.now(ZoneInfo('America/New_York')).isoformat()


def write_json(path, value):
  path = Path(path)
  temp = path.with_suffix(path.suffix + '.tmp')
  temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
  temp.replace(path)


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_runtime_provenance(record):
  """All three actual source digests are required, including old regressions."""
  for field, expected in EXPECTED_RUNTIME.items():
    if record.get(field) != expected:
      raise RuntimeError(f'Runtime backend fingerprint differs: {field}')
  return dict(EXPECTED_RUNTIME)


def validate_selected_runtime(path):
  """Check configuration AND current dependency bytes, without importing CUDA."""
  config=json.loads(Path(path).read_text())
  validate_runtime_provenance(config)
  package=Path(config['package_root'])/'mujoco_warp/_src'
  sources={}
  for field,expected in EXPECTED_RUNTIME.items():
    source=package/(field.removesuffix('_sha256')+'.py')
    if not source.is_file() or sha(source)!=expected:
      raise RuntimeError(f'Runtime dependency source differs: {field}: {source}')
    sources[field]=str(source)
  return {'config':config,'sources':sources,'expected_sha256':dict(EXPECTED_RUNTIME)}


def source_paths():
  paths = [ROOT / p for p in ('scripts/train.py', 'scripts/benchmark_him_tracking.py',
           'scripts/run_lp_acrl_cycle.py', 'scripts/run_lp_retrain_campaign.py', 'scripts/check_lp_initial_states.py', 'scripts/benchmark_lp_capacity.py', 'scripts/check_terrain_bank.py',
           'src/training_budget.py', 'src/mujoco_warp_runtime.py',
           'src/nan_diagnostics.py', 'src/terrain_initial_states.py', 'src/terrain_bank.py', 'src/training_terrains.py', 'src/terrain_asset_cache.py', 'src/tasks/__init__.py', 'mujoco_warp.runtime.local.json',
           'scripts/prepare_mujoco_warp_hfield_surface.py',
           'scripts/check_mujoco_warp_hfield_surface.py',
           'scripts/check_mujoco_warp_hfield_capture.py',
           'scripts/hfield_surface_reference.py')]
  paths += [p for p in (ROOT/'patches/mujoco_warp_3_11_hfield_surface').glob('*') if p.is_file()]
  for folder in ('src/tasks/velocity', 'src/benchmarks', 'src/assets/robots/unitree_go2'):
    paths += [p for p in (ROOT / folder).rglob('*') if p.is_file() and p.suffix in ('.py', '.xml')]
  return sorted(set(paths))


def summary(directory):
  """Declared cell-balanced errors; all-trial survival and failure-tail score."""
  directory = Path(directory)
  table = json.loads((directory / 'tracking_table.json').read_text())
  groups = {metric: [r['error'] for r in table if r['metric'] == metric]
            for metric in ('linear_error', 'angular_error')}
  if any(len(v) != 12 or any(x is None or not math.isfinite(x) for x in v) for v in groups.values()):
    raise ValueError('Expected 12 finite linear and 12 finite angular cells')
  with sqlite3.connect(f'file:{directory / "trials.sqlite"}?mode=ro', uri=True) as c:
    count, survival = c.execute('SELECT COUNT(*), AVG(survival) FROM trials').fetchone()
    ec, epte = c.execute('SELECT COUNT(*), AVG(epte_joint) FROM epte_trials').fetchone()
    if count != 9216 or ec != count:
      raise ValueError('Expected all 9216 trials including failure-tail scores')
    failures = dict(c.execute('SELECT failure, COUNT(*) FROM trials WHERE survival=0 GROUP BY failure'))
    conditions = [dict(zip(('condition','xy','yaw','survival','coverage','epte'), r)) for r in c.execute(
      'SELECT t.condition, AVG(t.linear_error), AVG(t.angular_error), AVG(t.survival), '
      'AVG(e.valid_steps*1.0/e.planned_steps), AVG(e.epte_joint) '
      'FROM trials t JOIN epte_trials e USING(condition,repeat,test) GROUP BY t.condition ORDER BY t.condition')]
  metrics = {'xy': sum(groups['linear_error'])/12, 'yaw': sum(groups['angular_error'])/12,
             'survival': survival, 'epte': epte}
  if not all(math.isfinite(v) for v in metrics.values()):
    raise ValueError('Nonfinite aggregate metric')
  passed = {k: (v >= TARGETS[k] if k == 'survival' else v <= TARGETS[k]) for k,v in metrics.items()}
  return {'directory': str(directory), 'metrics': metrics, 'targets': TARGETS,
          'target_checks': passed, 'target_met': all(passed.values()),
          'failures': failures, 'conditions': conditions}


def assessment(previous, current):
  """No statistical superiority claim from a single seed. A Pareto stop is a guard."""
  if previous is None:
    return {'decision': 'continue', 'reason': 'First clean-run milestone; no matched earlier milestone'}
  a,b = previous['metrics'],current['metrics']
  changes = {k: b[k]-a[k] for k in TARGETS}
  worse_or_equal = [b[k] <= a[k] if k == 'survival' else b[k] >= a[k] for k in TARGETS]
  strict = any(b[k] < a[k] if k == 'survival' else b[k] > a[k] for k in TARGETS)
  dominated = all(worse_or_equal) and strict
  return {'decision': 'needs_diagnosis' if dominated else 'continue', 'changes': changes,
          'reason': 'All four declared aggregate metrics are no better' if dominated else
                    'Valid evidence; not dominated on all four declared metrics',
          'caution': 'Fixed-dataset point estimates, not multi-seed significance or guaranteed learning gain'}


def stage_targets(total, milestones):
  if isinstance(total, bool) or not 1 <= total <= MAX_TOTAL:
    raise ValueError(f'Each fresh experiment must have 1..{MAX_TOTAL} updates')
  values = list(milestones)
  if values != sorted(set(values)) or any(x <= 0 or x >= total for x in values):
    raise ValueError('Milestones must be distinct increasing positive counts below total')
  return values + [total]


def continuation_targets(total, milestones, completed):
  targets = stage_targets(total, milestones)
  if isinstance(completed, bool) or not isinstance(completed, int) or completed < 0:
    raise ValueError('Initial completed updates must be a nonnegative integer')
  if completed >= total:
    raise ValueError('The requested total budget is already reached')
  return [target for target in targets if target > completed]


def resume_arguments(args):
  checkpoint = getattr(args, 'initial_checkpoint', None)
  completed = getattr(args, 'initial_completed_updates', None)
  benchmark = getattr(args, 'initial_benchmark', None)
  supplied = [value is not None for value in (checkpoint, completed, benchmark)]
  if any(supplied) and not all(supplied):
    raise ValueError('Resume requires initial_checkpoint, initial_completed_updates and initial_benchmark together')
  debit=getattr(args, 'uncheckpointed_updates_upper_bound', 0)
  if isinstance(debit, bool) or not isinstance(debit, int) or not 0 <= debit < args.total:
    raise ValueError('Uncheckpointed update debit must be a nonnegative count below the execution cap')
  if checkpoint is None:
    if debit:
      raise ValueError('Uncheckpointed update costs require an explicit resumed checkpoint')
    return None, 0, None
  if not Path(checkpoint).is_file() or not Path(benchmark).is_dir():
    raise FileNotFoundError('The initial checkpoint and evaluation must exist')
  final=args.total-debit
  continuation_targets(final, [v for v in args.milestones if v<final], completed)
  return Path(checkpoint).resolve(), completed, Path(benchmark).resolve()


def training_command(python, stage, target, name, checkpoint=None, *,
                     num_envs=6144, terrain_representation='atlas', recipe='legacy'):
  if type(num_envs) is not int or num_envs < 1:
    raise ValueError('A positive integer environment count is required')
  if terrain_representation not in ('atlas', 'bank'):
    raise ValueError('Unknown terrain representation')
  config = RECIPES[recipe]
  command = [python, '-u', '-m', 'scripts.train', 'Unitree-Go2-HIM-LP-ACRL',
     '--reward-profile', config['reward_profile'], '--env.scene.num-envs', str(num_envs),
     '--env.lp-acrl.terrain-representation', terrain_representation,
     '--env.lp-acrl.patch-size', '128', '--env.lp-acrl.temperature', '0.1',
     '--env.lp-acrl.use-epte-sp', str(config['use_epte_sp']), '--env.lp-acrl.sampling', 'adaptive',
     '--env.lp-acrl.command-profile', 'tracking_v1_1',
     '--env.sim.broadphase', 'nxn', '--total-iterations', str(target),
     '--agent.max-iterations', str(MAX_TOTAL), '--agent.seed', '42',
     '--agent.run-name', name, '--agent.experiment-name', 'go2_him',
     '--agent.logger', 'tensorboard', '--agent.resume', str(checkpoint is not None),
     '--enable-nan-guard', 'True', '--env.sim.nan-guard.buffer-size', '200',
     '--env.sim.nan-guard.max-envs-to-dump', '5',
     '--env.sim.nan-guard.output-dir', str(ROOT / 'artifacts/nan_debug' / name),
     '--log-root', str(ROOT / 'logs/rsl_rl'),
     '--run-directory-file', str(stage / 'run_directory.json'), '--skip-git-snapshot', 'True']
  command += ['--env.lp-acrl.initial-state-profile', config['initial_state_profile'],
              '--env.lp-acrl.episode-return-scale', '40',
              '--agent.algorithm.num-mini-batches', str(config['mini_batches'])]
  if recipe == 'planar_v3':
    # The admission fixture authors terrain with explicit seed 42. A null
    # generator seed instead draws a DIFFERENT seed from the environment RNG.
    command += ['--env.scene.terrain.terrain-generator.seed', '42']
  if checkpoint is not None:
    command += ['--checkpoint-file', str(checkpoint)]
  return command


def validate_checkpoint(path, expected, *, mini_batches=4, epochs=5, rollout_steps=24,
                        initial_state_proof=None, curriculum_score="episode_return"):
  # Called in a separate CPU-only process, after releasing the training GPU.
  import torch
  c = torch.load(path, map_location='cpu', weights_only=False)
  count = 0
  def check(v):
    nonlocal count
    if torch.is_tensor(v) and (v.is_floating_point() or v.is_complex()):
      if not torch.isfinite(v).all():
        raise ValueError('Checkpoint has a nonfinite tensor')
      count += 1
    elif isinstance(v, dict):
      for child in v.values(): check(child)
    elif isinstance(v, (list,tuple)):
      for child in v: check(child)
  check(c)
  if c.get('completed_learning_iterations') != expected or c.get('iter') != expected-1:
    raise ValueError('Successful-update counter / canonical checkpoint label mismatch')
  steps = sorted(set(float(s['step']) for s in c['ppo_optimizer_state_dict']['state'].values()))
  if steps != [float(expected*epochs*mini_batches)]:
    raise ValueError(f'Expected {epochs} epochs x {mini_batches} minibatches per completed rollout update')
  infos = c.get('infos') or {}
  if infos.get('env_state',{}).get('common_step_counter') != expected*rollout_steps:
    raise ValueError('Physical control-step count disagrees with completed rollout updates')
  if infos.get('lp_acrl') is None:
    raise ValueError('Curriculum is missing')
  if initial_state_proof is not None:
    proof=json.loads(Path(initial_state_proof).read_text())
    contract=infos['lp_acrl']['contract']
    if curriculum_score not in ('episode_return', 'epte_sp'):
      raise ValueError('Unknown declared curriculum score')
    if contract['cfg']['use_epte_sp'] is not (curriculum_score == 'epte_sp'):
      raise ValueError('Checkpoint curriculum score differs from the declared training recipe')
    if (contract['cfg']['initial_state_profile']!='terrain_poses_v1'
        # JSON is the persisted proof format: tuples become lists losslessly.
        # Compare canonical JSON, retaining EVERY model/resource/content field.
        or json.dumps(contract['context']['initial_states'],sort_keys=True,allow_nan=False)
           !=json.dumps(proof['initial_states'],sort_keys=True,allow_nan=False)):
      raise ValueError('Initial-state authoring or reward teacher is not reproducible across independent starts')
    if ('terminations' in proof and
        contract['context'].get('terminations') != proof['terminations']):
      raise ValueError('Checkpoint failure contract differs from fresh initial-state admission')
  return {'completed_learning_iterations':expected,'iteration':c['iter'],
          'finite_float_tensors': count, 'ppo_optimizer_steps': steps,
          'checkpoint_sha256': sha(path),
          'curriculum_score': curriculum_score if initial_state_proof is not None else None}


class Cycle:
  def __init__(self, args):
    self.args = args
    self.recipe = getattr(args, 'recipe', 'legacy')
    self.recipe_cfg = RECIPES[self.recipe]
    self.output = args.output_dir.resolve()
    self.state = {'status':'running', 'started':now(), 'driver_pid':os.getpid(),
                  'completed_updates':0, 'total_update_cap':args.total, 'stages':[]}
    self.env = {k:v for k,v in os.environ.items() if k not in
                ('PYTHONPATH','HIMLOCO_RUNTIME_CONFIG','WARP_CACHE_PATH')}
    self.env['CUDA_VISIBLE_DEVICES']='0'
    self.started = time.monotonic()
    self.child = None
    self.owns_output = False

  def record(self):
    self.state['heartbeat']=now()
    write_json(self.output/'state.json', self.state)

  def guard(self, gpu=False):
    if (self.output/'PAUSE').exists():
      raise RuntimeError('Explicit PAUSE requested; do not automatically restart or clear it')
    if (self.output/'STOP').exists():
      raise RuntimeError('Explicit STOP file requested termination; no automatic restart')
    if time.monotonic()-self.started > self.args.max_wall_hours*3600:
      raise TimeoutError('Overall wall-time limit reached')
    if gpu:
      processes = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                          '--format=csv,noheader'],text=True).strip()
      if processes:
        raise RuntimeError(f'GPU is not idle: {processes}')
    validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
    for relative,expected in self.fingerprints.items():
      if sha(ROOT/relative) != expected:
        raise RuntimeError(f'Source/runtime config changed during cycle: {relative}')

  def run(self, stage, command, output, *, cpu=False, timeout_hours=15):
    self.guard()
    env = dict(self.env)
    if cpu: env['CUDA_VISIBLE_DEVICES']=''
    write_json(output.with_suffix('.command.json'), {'argv':command,'cwd':str(ROOT),'time':now()})
    with output.open('x') as stream:
      self.child = subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,
                                    start_new_session=True)
      self.state.update(stage=stage,stage_started=now(),child_pid=self.child.pid)
      self.record()
      started = time.monotonic()
      while True:
        try:
          code = self.child.wait(timeout=15)
          break
        except subprocess.TimeoutExpired:
          if time.monotonic()-started > timeout_hours*3600:
            raise TimeoutError(f'{stage} exceeded time limit')
          self.guard()
          if self.recipe == 'planar_v3' and stage.startswith('train_') and not self.state.get('startup_verified'):
            location=output.parent/'run_directory.json'
            if location.exists():
              run_dir=Path(json.loads(location.read_text())['run_dir'])
              event_path=run_dir/'checkpoint_complete.json'
              if event_path.exists():
                event=json.loads(event_path.read_text())
                if (event['completed_updates'] < 1 or not event['nan_guard_enabled']
                    or event['guard_class'] != 'TrainingNanGuard' or not event['initial_state_key']
                    or sha(event['checkpoint']) != event['sha256']):
                  raise ValueError('Formal startup checkpoint/diagnostics proof is invalid')
                self.state['startup_verified']=True
                self.state['startup_checkpoint_event']=event
          self.record()
    self.state.setdefault('exit_codes',{})[stage]=code
    self.state['child_pid']=None
    self.record()
    self.child = None
    if code:
      raise RuntimeError(f'{stage} exited {code}; see {output}')

  def execute(self):
    # The old cycle remains explicit atlas/6144 unless a new run selects the
    # validated bank and its measured resource batch. Never infer this from a
    # run name or bypass the same-patch geometry/source correctness proof.
    terrain_validation = None
    if self.args.terrain_representation == 'bank':
      if self.args.terrain_validation_result is None:
        raise ValueError('Bank training requires the paired correctness validation result')
      from scripts.benchmark_lp_capacity import validate_gate
      proof = self.args.terrain_validation_result.resolve(strict=True)
      gate = validate_gate(proof, 128.)
      terrain_validation = {'path':str(proof), 'sha256':sha(proof),
                            'source_sha256':gate['source_sha256']}
    initial_state_validation = None
    if self.recipe == 'planar_v3':
      proof_path=getattr(self.args,'initial_state_validation_result',None)
      if proof_path is None:
        raise ValueError('planar_v3 requires the initial-state admission proof')
      proof_path=Path(proof_path).resolve(strict=True)
      proof=json.loads(proof_path.read_text())
      if (proof.get('status')!='passed' or proof.get('num_envs')!=self.args.num_envs
          or not proof.get('partial_reset_preserves_other_worlds')
          or not proof.get('root_positions_match_authored_distribution')
          or proof.get('contact_fraction',0)<.99 or proof.get('control_steps',0)<240):
        raise ValueError('Initial-state admission is incomplete or for a different batch')
      for relative,expected in proof['source_sha256'].items():
        if sha(ROOT/relative)!=expected:
          raise ValueError(f'Source changed since initial-state admission: {relative}')
      initial_state_validation={'path':str(proof_path),'sha256':sha(proof_path)}
    if self.output.exists():
      raise FileExistsError('Refusing to overwrite a cycle; inspect existing state first')
    self.output.mkdir(parents=True)
    self.owns_output = True
    selected=validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
    dependency=self.output/'dependency_at_launch';dependency.mkdir()
    for field,source in selected['sources'].items():
      (dependency/Path(source).name).write_bytes(Path(source).read_bytes())
    write_json(dependency/'provenance.json',selected)
    self.fingerprints = {str(p.relative_to(ROOT)):sha(p) for p in source_paths()}
    # Archive the actual source on this machine, not an assumed clean Git HEAD.
    for relative in self.fingerprints:
      target=self.output/'source_at_launch'/relative
      target.parent.mkdir(parents=True,exist_ok=True)
      target.write_bytes((ROOT/relative).read_bytes())
    write_json(self.output/'source_hashes.json', self.fingerprints)
    initial_checkpoint, initial_completed, initial_benchmark = resume_arguments(self.args)
    debit=getattr(self.args, 'uncheckpointed_updates_upper_bound', 0)
    final_learner_count=self.args.total-debit
    remaining_milestones=[v for v in self.args.milestones if v<final_learner_count]
    plan={'start':'checkpoint' if initial_checkpoint is not None else 'scratch',
          'initial_checkpoint':str(initial_checkpoint) if initial_checkpoint else None,
          'initial_completed_updates':initial_completed,
          'remaining_update_budget':final_learner_count-initial_completed,
          'uncheckpointed_updates_upper_bound':debit,
          'final_learner_update_count':final_learner_count,
          'total_update_cap':self.args.total,
          'milestones_completed_updates':continuation_targets(final_learner_count,remaining_milestones,initial_completed),
          'num_envs':self.args.num_envs, 'terrain_representation':self.args.terrain_representation,
          'terrain_validation':terrain_validation,'initial_state_validation':initial_state_validation,
          'remaining_control_transitions_at_selected_batch':(final_learner_count-initial_completed) * 24 * self.args.num_envs,
          'recipe':self.recipe,'recipe_config':self.recipe_cfg,
          'confirmation_seed':20261110,'command_profile':'tracking_v1_1','targets':TARGETS,'benchmark':{'tests':512,'repeats':1,'batch_size':512,'seed':20261010},
          'runtime_collision_sha256':EXPECTED_COLLISION,'runtime_source_sha256':dict(EXPECTED_RUNTIME),
          'references':{'baseline':str(self.args.baseline),'reference':str(self.args.reference)},'timezone':'America/New_York',
          'no_automatic_retries':True,'no_automatic_algorithm_tuning':True,
          'max_wall_hours':self.args.max_wall_hours}
    write_json(self.output/'plan.json',plan)
    self.state.update(num_envs=self.args.num_envs,terrain_representation=self.args.terrain_representation,
      total_update_cap=self.args.total,uncheckpointed_updates_upper_bound=debit,
      execution_updates_upper_bound=initial_completed+debit,final_learner_update_count=final_learner_count)
    self.record()
    self.guard(gpu=True)
    validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
    self.run('preflight_runtime',[sys.executable,'-c',
      'from src.mujoco_warp_runtime import configure_runtime, verify_runtime; '
      'configure_runtime(); import json; p=verify_runtime(); '
      'from scripts.run_lp_acrl_cycle import validate_runtime_provenance; '
      'validate_runtime_provenance(p); '
      'print(json.dumps(p,indent=2))'],self.output/'preflight_runtime.json',cpu=True,timeout_hours=.25)
    references = [('baseline',self.args.baseline),('reference',self.args.reference)]
    if initial_benchmark is not None:
      references.append(('resume', initial_benchmark))
    for label,reference in references:
      self.run('preflight_'+label,[sys.executable,'-m','scripts.benchmark_him_tracking','verify',str(reference)],
               self.output/f'preflight_{label}.json',cpu=True,timeout_hours=.25)
      validate_runtime_provenance(json.loads((reference/'runtime.json').read_text()))
    self.run('preflight_pairing',[sys.executable,'-m','scripts.benchmark_him_tracking','compare',
             str(self.args.reference),str(self.args.baseline),'--output-dir',str(self.output/'preflight_pairing')],
             self.output/'preflight_pairing.log',cpu=True,timeout_hours=.25)
    checkpoint=initial_checkpoint
    previous=None
    if initial_checkpoint is not None:
      self.run(f'initial_checkpoint_{initial_completed}',[sys.executable,'-m','scripts.run_lp_acrl_cycle',
        'validate-checkpoint',str(initial_checkpoint),'--expected',str(initial_completed),
        '--mini-batches',str(self.recipe_cfg['mini_batches'])],
        self.output/'initial_checkpoint_validation.json',cpu=True,timeout_hours=.25)
      manifest=json.loads((initial_benchmark/'manifest.json').read_text())
      if manifest['checkpoint']['sha256'] != sha(initial_checkpoint):
        raise ValueError('Resume evaluation does not refer to the exact initial checkpoint')
      self.run('preflight_resume_pairing',[sys.executable,'-m','scripts.benchmark_him_tracking','compare',
        str(self.args.reference),str(initial_benchmark),'--output-dir',str(self.output/'preflight_resume_pairing')],
        self.output/'preflight_resume_pairing.log',cpu=True,timeout_hours=.25)
      previous=summary(initial_benchmark)
      self.state.update(completed_updates=initial_completed,checkpoint=str(initial_checkpoint),
        initial_checkpoint=str(initial_checkpoint),initial_benchmark=str(initial_benchmark))
      self.state['stages'].append({'completed_updates':initial_completed,'checkpoint':str(initial_checkpoint),
        'benchmark':str(initial_benchmark),'metrics':previous['metrics'],'target_met':previous['target_met'],
        'kind':'verified_resume_baseline'})
      self.record()
    for target in plan['milestones_completed_updates']:
      self.guard(gpu=True)
      stage=self.output/f'updates_{target:05d}'
      stage.mkdir()
      name=self.args.run_name+f'-c{target}'
      self.run(f'train_{target}',training_command(sys.executable,stage,target,name,checkpoint,
               num_envs=self.args.num_envs,terrain_representation=self.args.terrain_representation,recipe=self.recipe),stage/'training_stdout.log')
      directory=Path(json.loads((stage/'run_directory.json').read_text())['run_dir'])
      runtime=json.loads((directory/'params/runtime_rank0.json').read_text())
      validate_runtime_provenance(runtime)
      checkpoint=directory/f'model_{target-1}.pt'
      self.run(f'checkpoint_{target}',[sys.executable,'-m','scripts.run_lp_acrl_cycle','validate-checkpoint',
               str(checkpoint),'--expected',str(target),'--mini-batches',str(self.recipe_cfg['mini_batches'])],stage/'checkpoint_validation.json',cpu=True,timeout_hours=.25)
      self.state['completed_updates']=target
      self.state['execution_updates_upper_bound']=target+debit
      self.state['checkpoint']=str(checkpoint)
      self.record()
      self.guard(gpu=True)
      benchmark=self.output/f'benchmark_model{target-1}'
      self.run(f'benchmark_{target}',[sys.executable,'-u','-m','scripts.benchmark_him_tracking','run',
               '--checkpoint',str(checkpoint),'--label',name+f'-model{target-1}',
               '--tests','512','--repeats','1','--batch-size','512','--seed','20261010',
               '--device','cuda:0','--output-dir',str(benchmark)],stage/'benchmark_stdout.log',timeout_hours=2)
      self.run(f'verify_{target}',[sys.executable,'-m','scripts.benchmark_him_tracking','verify',str(benchmark)],
               stage/'benchmark_verification.json',cpu=True,timeout_hours=.25)
      runtime=json.loads((benchmark/'runtime.json').read_text())
      validate_runtime_provenance(runtime)
      # Strict pairing/execution checks before accepting or interpreting metrics.
      for label,reference in [('baseline',self.args.baseline),('reference',self.args.reference)]:
        self.run(f'compare_{label}_{target}',[sys.executable,'-m','scripts.benchmark_him_tracking','compare',
                  str(reference),str(benchmark),'--output-dir',str(stage/f'compare_{label}')],
                  stage/f'compare_{label}.log',cpu=True,timeout_hours=.25)
      current=summary(benchmark)
      decision=assessment(previous,current)
      write_json(stage/'assessment.json',{'summary':current,'assessment':decision})
      self.state['stages'].append({'completed_updates':target,'checkpoint':str(checkpoint),
                 'benchmark':str(benchmark),'metrics':current['metrics'],
                 'target_met':current['target_met'],'assessment':decision})
      self.record()
      self.write_report()
      if self.recipe == 'planar_v3' and current['target_met']:
        # Independent fixed seed, same checkpoint. No target-dependent retraining
        # or selective omission of failed trials. Verification remains mandatory.
        confirmation=self.output/f'confirmation_model{target-1}'
        self.run(f'confirmation_{target}',[sys.executable,'-u','-m','scripts.benchmark_him_tracking','run',
          '--checkpoint',str(checkpoint),'--label',name+'-independent-confirmation',
          '--tests','512','--repeats','1','--batch-size','512','--seed','20261110',
          '--device','cuda:0','--output-dir',str(confirmation)],stage/'confirmation_stdout.log',timeout_hours=2)
        self.run(f'verify_confirmation_{target}',[sys.executable,'-m','scripts.benchmark_him_tracking','verify',str(confirmation)],
          stage/'confirmation_verification.json',cpu=True,timeout_hours=.25)
        validate_runtime_provenance(json.loads((confirmation/'runtime.json').read_text()))
        confirmed=summary(confirmation)
        self.state.update(confirmation=confirmed,status='complete_target_met' if confirmed['target_met'] else 'needs_diagnosis',
                          reason='Independent target confirmation' if confirmed['target_met'] else 'Target did not replicate on independent seed',finished=now())
        break
      if target == final_learner_count:
        self.state.update(status='complete_target_met' if current['target_met'] else 'complete_budget_exhausted',
                          stage='complete',finished=now())
        break
      if decision['decision']=='needs_diagnosis':
        self.state.update(status='needs_diagnosis',finished=now())
        break
      if self.recipe == 'planar_v3' and target >= 5401 and len(self.state['stages']) >= 3:
        # Resource-stop rule, not a claim of statistical convergence. Stop only
        # if two full intervals fail to improve ANY declared metric by >=1%.
        recent=self.state['stages'][-3:]
        flat=True
        for left,right in zip(recent,recent[1:]):
          for key in TARGETS:
            a,b=left['metrics'][key],right['metrics'][key]
            improvement=(b-a) if key=='survival' else (a-b)
            if improvement >= .01 * max(abs(a),1e-12): flat=False
        if flat:
          self.state.update(status='needs_diagnosis',reason='Two milestone intervals without >=1% gain on any declared metric',finished=now())
          break
      previous=current
      # No approval queue here: a verified, non-dominated stage proceeds immediately.
    self.record()
    self.write_report()

  def write_report(self):
    lines=['# LP-ACRL 自动阶段运行状态','',f'更新时间：{now()}（America/New_York）',
       f'状态：`{self.state["status"]}`；单次从零实验上限：{self.args.total} 次更新。','',
       '正常阶段自动衔接；故障不重试、不回滚、不自动改奖励或温度。',
       '指标是固定数据集点估计，不代表跨随机种子统计显著性。',
       f'未入检查点的已执行更新预算扣款上界：{self.state.get("uncheckpointed_updates_upper_bound",0)}；'
       f'本轮最终策略成功更新计数：{self.state.get("final_learner_update_count",self.args.total)}。'
       '策略/优化器计数保持原义，不伪造迭代编号；二者之和不超过执行预算。','',
       '| 累计更新 | XY m/s | yaw rad/s | 存活率 | 失败惩罚 EPTE | 达标 |',
       '|---:|---:|---:|---:|---:|---|']
    for s in self.state['stages']:
      m=s['metrics'];lines.append(f'|{s["completed_updates"]}|{m["xy"]:.4f}|{m["yaw"]:.4f}|{m["survival"]:.2%}|{m["epte"]:.4f}|{s["target_met"]}|')
    lines += ['', '目标：XY≤0.24、yaw≤0.07、存活率≥98.5%、EPTE≤0.255。',
              '到达预算即停止训练，无论是否达标；未达标不会自动无限重训。',
              '终止条件：NaN/子进程失败、无效权重、依赖或源码指纹漂移、评测完整性/配对失败、',
              f'新阶段四项总指标均不优于前阶段且至少一项变差、{self.args.max_wall_hours:g}小时总时限、显式STOP文件。',
              '关键问题须有单独证据及回归测试后再修复；此驱动不臆测根因或擅改算法。']
    (self.output/'status_report.md').write_text('\n'.join(lines)+'\n')


def main():
  parser=argparse.ArgumentParser(description=__doc__)
  sub=parser.add_subparsers(dest='action',required=True)
  valid=sub.add_parser('validate-checkpoint')
  valid.add_argument('checkpoint',type=Path);valid.add_argument('--expected',type=int,required=True)
  valid.add_argument('--mini-batches',type=int,default=4)
  valid.add_argument('--initial-state-proof',type=Path)
  valid.add_argument('--curriculum-score',choices=('episode_return','epte_sp'),default='episode_return',
                     help='Declared task-score units; independent of authored geometry and raw PPO reward')
  run=sub.add_parser('run')
  run.add_argument('--output-dir',type=Path,required=True)
  run.add_argument('--run-name',default='Go2-HIM-LP-ACRL-1.4-r3-hfsurface-trackv1.1-size128-t0.1')
  run.add_argument('--baseline',type=Path,required=True)
  run.add_argument('--reference',type=Path,required=True)
  run.add_argument('--total',type=int,default=MAX_TOTAL)
  run.add_argument('--recipe',choices=tuple(RECIPES),default='legacy')
  run.add_argument('--num-envs',type=int,default=6144,help='Explicit measured training batch; no automatic resizing')
  run.add_argument('--terrain-representation',choices=('atlas','bank'),default='atlas')
  run.add_argument('--terrain-validation-result',type=Path,
                   help='Required for bank: same-patch paired correctness result with matching source fingerprints')
  run.add_argument('--initial-state-validation-result',type=Path)
  run.add_argument('--milestones',nargs='*',type=int,default=[2001,5401])
  run.add_argument('--max-wall-hours',type=float,default=36.)
  run.add_argument('--initial-checkpoint',type=Path)
  run.add_argument('--initial-completed-updates',type=int)
  run.add_argument('--initial-benchmark',type=Path)
  run.add_argument('--uncheckpointed-updates-upper-bound',type=int,default=0,
                   help='Audited cost of successful updates lost after the initial checkpoint; subtract from the original execution cap')
  args=parser.parse_args()
  if args.action=='validate-checkpoint':
    print(json.dumps(validate_checkpoint(args.checkpoint,args.expected,mini_batches=args.mini_batches,initial_state_proof=args.initial_state_proof,curriculum_score=args.curriculum_score),indent=2));return
  stage_targets(args.total,args.milestones)
  resume_arguments(args)
  if args.num_envs < 1:
    raise ValueError('A positive integer environment count is required')
  if args.max_wall_hours<=0 or not math.isfinite(args.max_wall_hours):
    raise ValueError('A positive finite wall-time limit is required')
  if not args.baseline.is_dir() or not args.reference.is_dir():
    raise FileNotFoundError('Matched reference evaluation directories are required')
  # Explicit machine boundary: this is not a local GPU entry point.
  if str(ROOT) != '/XYFS02/HDD_POOL/sysu_pww/sysu_pww_2/jxchen/himloco':
    raise RuntimeError('This cycle is configured exclusively for runner-29155727; do not run local GPU jobs')
  cycle=Cycle(args)
  lock_path=ROOT/'artifacts/experiment/.lp_acrl_cycle_gpu0.lock'
  def terminate(signum,frame):
    raise RuntimeError(f'Driver received signal {signum}')
  signal.signal(signal.SIGTERM,terminate)
  with lock_path.open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
      cycle.execute()
    except BaseException as error:
      if cycle.child is not None and cycle.child.poll() is None:
        os.killpg(cycle.child.pid,signal.SIGTERM)
        try: cycle.child.wait(timeout=30)
        except subprocess.TimeoutExpired:
          os.killpg(cycle.child.pid,signal.SIGKILL)
          cycle.child.wait()
      if cycle.owns_output:
        status=('paused_user' if (cycle.output/'PAUSE').exists() else 'stopped_user' if (cycle.output/'STOP').exists() else 'stopped_budget' if isinstance(error,TimeoutError) else 'failed')
        cycle.state.update(status=status,finished=now(),error=str(error),child_pid=None)
        cycle.record();cycle.write_report()
      raise


if __name__=='__main__':
  main()
