"""Server-only v2 admission -> measured capacity -> bounded train/evaluate cycle.

An ordinary subprocess supervisor, not another model. No numerical masking,
algorithm fallback, blind retry, failure filtering or implicit hyperparameter
search. Key-node and terminal state are consumed by the native goal watcher.
"""
from __future__ import annotations

from src.experiment_control.server_runtime import candidate_capacity_available
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from scripts.run_lp_acrl_cycle import (source_paths, sha, write_json, now,
                                      validate_selected_runtime, validate_runtime_provenance)
from scripts.benchmark_lp_capacity import validate_gate
from src.experiment_control.server_runtime import require_server_workspace, validate_gpu_ledger_binding, GPU_LOCK
from src.experiment_control.blind_campaign import VERSION, MILESTONES, training_command, select_capacity, plateau_review
from src.experiment_control.blind_training import REWARD_PROFILE, TERMINATE_BODY_GROUND_CONTACT
from src.experiment_control.him_interface_recipe import USE_EPTE_SCORE
from src.experiment_control.paper_tracking_goal import assess_benchmark
from src.experiment_control.posture_probe import admitted_posture_env_counts

ROOT=Path(__file__).resolve().parents[1]


def campaign_source_paths(*, capture_actuation=False, capture_posture=False):
    """One file manifest for release admission and the live fingerprint guard."""
    paths=set(source_paths()) | set((ROOT/'src/experiment_control').glob('*.py'))
    paths.update(ROOT/name for name in (
        'scripts/run_blind_locomotion_campaign.py', 'scripts/benchmark_blind_locomotion_training.py',
        'scripts/capture_him_auxiliary.py', 'scripts/replay_him_auxiliary.py',
        'scripts/migrate_him_curriculum_score.py',
        'src/experiment_control/him_auxiliary_capture.py', 'src/experiment_control/him_auxiliary_audit.py',
    ))
    if capture_actuation:
        paths.update(ROOT/name for name in ('scripts/capture_him_actuation.py', 'scripts/benchmark_blind_loco.py'))
    if capture_posture:
        paths.update(ROOT/name for name in ('scripts/diagnose_flat_posture.py',
            'scripts/run_posture_backend_probe.py','sim2sim/__init__.py','sim2sim/snapshot.py'))
    missing=[str(p) for p in sorted(paths) if not p.is_file()]
    if missing:
        raise FileNotFoundError('Incomplete campaign release: '+', '.join(missing))
    return sorted(paths)


class BudgetExceeded(RuntimeError):pass
class UserHold(RuntimeError):pass


class Campaign:
    def __init__(self,args):
        self.args=args;self.output=args.output_dir.resolve();self.started=time.monotonic()
        self.child=None;self.monitor=None;self.job_started=None;self.job_index=None
        self.owns_ledger=False;self.owns_output=False
        self.reused_artifacts={}
        self.state={'version':VERSION,'status':'running','stage':'initializing','started':now(),
                    'driver_pid':os.getpid(),'child_pid':None,'completed_updates':0,'stages':[],
                    'seed':args.seed,'source_root':str(ROOT),'no_local_gpu':True,
                    'all_failures_retained':True,'preflight_complete':False,'startup_verified':False}
        self.env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','HIMLOCO_RUNTIME_CONFIG','WARP_CACHE_PATH')}
        self.env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')

    def publish(self):
        self.state.update(heartbeat=now(),elapsed_seconds=time.monotonic()-self.started)
        if self.owns_output:write_json(self.output/'state.json',self.state)
        if self.owns_ledger:
            if self.job_started is not None:
                self.ledger['jobs'][self.job_index]['running_elapsed_seconds']=time.monotonic()-self.job_started
            write_json(self.args.ledger,self.ledger)

    def guard(self):
        for parent in (self.output,self.args.contract.parent):
            for marker in ('PAUSE','STOP'):
                if (parent/marker).exists():raise UserHold(f'Explicit {parent/marker}; no automatic restart')
        if sha(self.args.contract)!=self.contract_sha:raise RuntimeError('Goal contract identity changed')
        validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
        for path,digest in getattr(self,'reused_artifacts',{}).items():
            if sha(path)!=digest:raise RuntimeError('Reused evidence changed: '+path)
        for relative,digest in self.fingerprints.items():
            if sha(ROOT/relative)!=digest:raise RuntimeError(f'Frozen source changed: {relative}')
        current=0. if self.job_started is None else time.monotonic()-self.job_started
        limit=self.ledger['limit_gpu_seconds']
        if limit is not None and self.ledger['consumed_gpu_seconds']+current>=limit:
            raise BudgetExceeded('Total GPU budget exhausted')
        if time.monotonic()-self.started>self.args.max_wall_hours*3600:
            raise BudgetExceeded('Explicit campaign wall limit reached')

    def stop_child(self):
        if self.child is not None and self.child.poll() is None:
            try:os.killpg(self.child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:self.child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid,signal.SIGKILL);self.child.wait()
        self.child=None;self.state['child_pid']=None
        if self.monitor is not None:
            self.monitor.terminate();self.monitor.wait();self.monitor=None

    def run(self,stage,command,*,gpu=True,timeout_seconds=3600):
        self.guard()
        if gpu:
            occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
            if occupied:raise RuntimeError('GPU occupied by another live job; do not preempt: '+occupied)
            self.job_started=time.monotonic();self.job_index=len(self.ledger['jobs'])
            self.ledger['jobs'].append({'name':stage,'campaign':str(self.output),'pid':os.getpid(),
                'status':'running','started':now(),'gpu_seconds':None})
        self.state.update(stage=stage);self.publish()
        write_json(self.output/(stage+'.command.json'),{'argv':command,'cwd':str(ROOT),'time':now(),
            'CUDA_VISIBLE_DEVICES':'0' if gpu else ''})
        env=dict(self.env)
        if not gpu:env['CUDA_VISIBLE_DEVICES']=''
        result='failed';begin=time.monotonic()
        try:
            with (self.output/(stage+'.log')).open('x') as log, (self.output/(stage+'.gpu.csv')).open('x') as telemetry:
                if gpu:
                    self.monitor=subprocess.Popen(['nvidia-smi','--id=0','--query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw',
                        '--format=csv,noheader,nounits','--loop-ms=500'],stdout=telemetry,stderr=subprocess.STDOUT)
                self.child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                self.state['child_pid']=self.child.pid;self.publish()
                while self.child.poll() is None:
                    self.guard()
                    if time.monotonic()-begin>timeout_seconds:raise BudgetExceeded(f'{stage} explicit time limit')
                    self.publish();time.sleep(10)
                code=self.child.wait();self.child=None;self.state['child_pid']=None
                self.state.setdefault('exit_codes',{})[stage]=code
                if code:raise RuntimeError(f'{stage} exited {code}; inspect original log; no automatic retry')
                result='complete'
        finally:
            self.stop_child()
            if gpu:
                elapsed=time.monotonic()-self.job_started
                self.ledger['consumed_gpu_seconds']+=elapsed
                self.ledger['jobs'][self.job_index].update(status=result,finished=now(),gpu_seconds=elapsed)
                self.ledger['jobs'][self.job_index].pop('running_elapsed_seconds',None)
                self.job_started=None;self.job_index=None
            self.publish()

    def initialize(self):
        require_server_workspace(ROOT)
        if self.output.exists():raise FileExistsError('Never overwrite/resume an unreviewed campaign output')
        self.contract=json.loads(self.args.contract.read_text());self.contract_sha=sha(self.args.contract)
        self.ledger=json.loads(self.args.ledger.read_text())
        validate_gpu_ledger_binding(self.ledger,self.contract,self.contract_sha)
        if any(job['status']=='running' for job in self.ledger['jobs']):
            raise RuntimeError('Unresolved GPU job in budget; audit before another launch')
        if getattr(self.args,'initial_checkpoint',None) is not None:
            from src.experiment_control.him_score_migration import admit_migrated_checkpoint
            if (self.args.initial_checkpoint_receipt is None or
                    not 1 <= self.args.initial_completed_updates < min(MILESTONES)):
                raise ValueError('Warm start requires an explicit score migration receipt and valid inherited updates')
            self.initial_migration = admit_migrated_checkpoint(self.args.initial_checkpoint,
                self.args.initial_checkpoint_receipt, version=VERSION)
            self.reused_artifacts.update(self.initial_migration['immutable_artifacts_sha256'])
            self.state.update(initial_checkpoint=str(self.args.initial_checkpoint),
                inherited_successful_updates=self.args.initial_completed_updates,
                fresh_curriculum_score_windows=True)
        elif getattr(self.args,'initial_checkpoint_receipt',None) is not None:
            raise ValueError('Migration receipt requires its actual warm-start checkpoint')
        self.owns_ledger=True;self.output.mkdir(parents=True);self.owns_output=True
        self.fingerprints={str(p.relative_to(ROOT)):sha(p) for p in
            campaign_source_paths(capture_actuation=bool(self.args.capture_actuation_at),
                capture_posture=getattr(self.args,'posture_reference',None) is not None)}
        write_json(self.output/'source_hashes.json',self.fingerprints)
        for relative in self.fingerprints:
            target=self.output/'source_at_launch'/relative;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((ROOT/relative).read_bytes())
        write_json(self.output/'plan.json',{'version':VERSION,'seed':self.args.seed,'milestones':MILESTONES,
            'candidate':REWARD_PROFILE,'terminate_body_ground_contact':TERMINATE_BODY_GROUND_CONTACT,
            'comparison':f'Isolated {VERSION} recipe with reward profile {REWARD_PROFILE}; frozen tracking evaluation unchanged',
            'capacity_cases':self.args.env_counts,'capacity_choice':'Maximum measured complete-update env-steps/s; never largest batch by assumption',
            'optimizer_epochs':5,'optimizer_minibatches':8,'rollout_steps':24,
            'auxiliary_capture_nodes':self.args.capture_auxiliary_at,
            'actuation_capture_nodes':self.args.capture_actuation_at,
            'gates':['fixed dependency bytes','same-patch geometry proof','real policy-chain observational audit',
                     'complete training-update capacity','fresh initial-state admission','checkpoint successful-update counters',
                     'all-trial frozen benchmark raw hashes and compiled physics'],
            'budgets':self.contract['limits'],'contract_sha256':self.contract_sha,
            'no_automatic_algorithm_fallback_or_retry':True,
            'difficulty_branch':'Authorized but not triggered; engineering-plateau review is NOT proof of a fundamental algorithm limit'})
        if getattr(self.args,'posture_reference',None) is not None:
            from src.experiment_control.posture_probe import load_training_admission
            self.posture_reference=load_training_admission(self.args.posture_reference,
                version=VERSION,reward_profile=REWARD_PROFILE,milestones=MILESTONES)
            admitted_counts=admitted_posture_env_counts(self.posture_reference)
            if (not admitted_counts or any(type(n) is not int or n<12288 for n in admitted_counts)
                or len(set(admitted_counts))!=len(admitted_counts)
                or not set(self.args.env_counts)<=set(admitted_counts)):
                raise ValueError('Capacity batch sizes differ from the reviewed posture admission')
            self.reused_artifacts.update(self.posture_reference['immutable_artifacts_sha256'])
            self.reused_artifacts[str(self.args.posture_reference.resolve())]=sha(self.args.posture_reference)
            plan=json.loads((self.output/'plan.json').read_text())
            plan.update(posture_admission=str(self.args.posture_reference),
                posture_at_every_milestone=True,review_required_after_last_milestone=True)
            write_json(self.output/'plan.json',plan)
        self.publish()

    def initial_state_command(self, count):
        command = [sys.executable, '-u', '-m', 'scripts.check_lp_initial_states',
            '--output-dir', str(self.output / 'admission'), '--num-envs', str(count),
            '--steps', '240', '--reward-profile', REWARD_PROFILE, '--seed', str(self.args.seed)]
        if TERMINATE_BODY_GROUND_CONTACT:
            command.append('--terminate-body-ground-contact')
        return command

    def validate_cli_contract(self):
        """Parse the actual admission commands before spending GPU time."""
        from scripts.check_lp_initial_states import build_parser
        commands = [self.initial_state_command(count) for count in self.args.env_counts]
        for command in commands:
            build_parser().parse_args(command[4:])
        write_json(self.output / 'cli_contract.json', {
            'status': 'passed', 'gpu_used': False, 'reward_profile': REWARD_PROFILE,
            'parser_source_sha256': sha(ROOT / 'scripts/check_lp_initial_states.py'),
            'commands': commands,
        })

    def measure_posture(self,target,checkpoint):
        reference=getattr(self,'posture_reference',None)
        if reference is None:return
        if self.state['selected_num_envs'] not in admitted_posture_env_counts(reference):
            raise RuntimeError('Posture training batch differs from reviewed admission')
        stage=f'posture_{target}'
        directory=self.output/stage
        self.run(stage,[sys.executable,'-u','-m','scripts.diagnose_flat_posture',
            '--checkpoint',str(checkpoint),'--cpu-reference',reference['cpu_reference_directory'],
            '--physical-reference-only','--output-dir',str(directory),
            '--ledger',str(self.args.ledger),'--stage',stage,
            '--num-envs',str(self.state['selected_num_envs'])],timeout_seconds=1200)
        result=json.loads((directory/'posture_quality.json').read_text())
        if (result.get('schema')!='original-backend-nominal-posture-v2-onset'
            or result['status']!='collected' or result['checkpoint_sha256']!=sha(checkpoint)
            or result['nan_guard_class']!='TrainingNanGuard' or result['policy_unchanged'] is not True
            or result['groups']!=28 or len(result['runs'])!=28
            or result['num_envs']!=self.state['selected_num_envs']
            or result['robot_drive_solver_check']['status']!='passed'
            or result['initial_state_check']['status']!='passed'
            or result['cpu_reference_role']!='physical_model_and_reset_only'):
            raise RuntimeError('Posture numerical/source/checkpoint evidence is incomplete')
        record={'directory':str(directory),'sha256':sha(directory/'posture_quality.json'),
            'assessment_schema':result['schema'],
            'accepted':result['accepted'],'accepted_runs':result['accepted_runs'],'total_runs':28}
        self.state.setdefault('posture_assessments',{})[str(target)]=record
        self.publish()

    def benchmark(self,target,checkpoint,seed,*,formal=False):
        tag=f'eval_{target}_seed{seed}'+('_formal' if formal else '')
        directory=self.output/tag
        self.run(tag,[sys.executable,'-u','-m','scripts.benchmark_him_tracking','run',
            '--checkpoint',str(checkpoint),'--label',f'Go2 blind {VERSION} seed{self.args.seed} update{target}',
            '--tests','4096' if formal else '512','--repeats','5' if formal else '1','--batch-size','512',
            '--seed',str(seed),'--device','cuda:0','--output-dir',str(directory)],timeout_seconds=8*3600 if formal else 3600)
        self.run(tag+'_verify',[sys.executable,'-m','scripts.benchmark_him_tracking','verify',str(directory)],gpu=False)
        validate_runtime_provenance(json.loads((directory/'runtime.json').read_text()))
        if not formal and seed==20261010:
            for label,reference in [('HIM31',self.args.baseline),('LP16',self.args.reference)]:
                self.run(tag+'_pair_'+label,[sys.executable,'-m','scripts.benchmark_him_tracking','compare',
                    str(reference),str(directory),'--output-dir',str(self.output/(tag+'_vs_'+label))],gpu=False)
        if not formal and seed==20261010:self.measure_posture(target,checkpoint)
        result=assess_benchmark(self.contract,directory)
        write_json(self.output/(tag+'_assessment.json'),result)
        return result

    def capture_auxiliary(self,target,checkpoint,count):
        # Optional evidence-only nodes: the live 2.2 campaign is unchanged. The
        # existing runner owns GPU serialization, wall limits and budget charges.
        if target not in self.args.capture_auxiliary_at:return None
        stage=f'him_auxiliary_{target}';directory=self.output/stage
        self.run(stage,[sys.executable,'-u','-m','scripts.capture_him_auxiliary',
            '--checkpoint',str(checkpoint),'--num-envs',str(count),
            '--output-dir',str(directory),'--ledger',str(self.args.ledger),'--stage',stage],
            gpu=True,timeout_seconds=1800)
        replay=self.output/(stage+'_cpu_replay')
        self.run(stage+'_cpu_replay',[sys.executable,'-u','-m','scripts.replay_him_auxiliary',
            str(directory/'snapshot'),'--output-dir',str(replay)],gpu=False,timeout_seconds=600)
        return json.loads((replay/'result.json').read_text())

    def capture_actuation(self,target,checkpoint,reference):
        if target not in self.args.capture_actuation_at:return None
        stage=f'him_actuation_{target}';directory=self.output/stage
        self.run(stage,[sys.executable,'-u','-m','scripts.capture_him_actuation',
            '--checkpoint',str(checkpoint),'--reference',str(reference),
            '--output-dir',str(directory),'--ledger',str(self.args.ledger),'--stage',stage],
            gpu=True,timeout_seconds=900)
        result=json.loads((directory/'manifest.json').read_text())
        if result['status']!='complete' or len(result['cases'])!=4:
            raise RuntimeError('Incomplete native actuation diagnostic')
        return {'directory':str(directory),'cases':result['cases'],'no_learning':True}

    def review_posture_progress(self,entry):
        """Behavioral failure ends this segment even when tracking improves."""
        target=entry['completed_updates']
        record=self.state.get('posture_assessments',{}).get(str(target))
        if (getattr(self,'posture_reference',None) is None or record is None
            or record.get('assessment_schema')!='original-backend-nominal-posture-v2-onset'
            or type(record.get('accepted')) is not bool
            or type(record.get('accepted_runs')) is not int
            or type(record.get('total_runs')) is not int
            or record['total_runs']!=28 or not 0<=record['accepted_runs']<=28
            or record['accepted']!=(record['accepted_runs']==28)):
            raise RuntimeError('Complete consistent basic-posture evidence is required before continuation')
        entry['posture_assessment']=record
        self.state['stages'].append(entry)
        admitted=record['accepted'] and target!=MILESTONES[-1]
        self.state['training_continuation_admitted']=admitted
        if not admitted:
            reason=('Basic posture failed; diagnose before further training updates'
                    if not record['accepted'] else
                    'Bounded training complete; review basic posture and tracking before further updates')
            self.state.update(status='needs_diagnosis',stage='posture_admission_review',
                reason=reason,posture_review_completed_updates=target,finished=now())
        self.publish()
        return not admitted

    def checkpoint_validation_command(self, checkpoint, completed):
        return [sys.executable, '-m', 'scripts.run_lp_acrl_cycle', 'validate-checkpoint',
                str(checkpoint), '--expected', str(completed), '--mini-batches', '8',
                '--initial-state-proof', str(self.output/'admission/result.json'),
                '--curriculum-score', 'epte_sp' if USE_EPTE_SCORE else 'episode_return']

    def execute(self):
        if getattr(self.args,'posture_reference',None) is None:
            raise ValueError('Reviewed basic-posture admission is required before training')
        self.initialize();self.validate_cli_contract();python=sys.executable
        geometry=self.args.geometry_proof
        if geometry is None:
            geometry=self.output/'geometry/result.json'
            self.run('geometry_proof',[python,'-u','-m','scripts.check_terrain_bank',
                '--output-dir',str(geometry.parent),'--reward-profile',REWARD_PROFILE,
                '--patch-size','128','--levels','10','--steps','32',
                '--positions','center','interior','x_minus','x_plus','y_minus','y_plus',
                '--terminate-body-ground-contact'])
        gate=validate_gate(geometry,128.,terminate_body_ground_contact=TERMINATE_BODY_GROUND_CONTACT,
            reward_profile=REWARD_PROFILE)
        runtime=geometry.parent/'runtime.json'
        validate_runtime_provenance(json.loads(runtime.read_text()))
        self.reused_artifacts.update({str(path.resolve()):sha(path) for path in (geometry,runtime)})
        write_json(self.output/'geometry_admission.json',{'status':'passed','proof':str(geometry),
            'sha256':sha(geometry),'checked_source_sha256':gate['source_sha256'],
            'fresh':self.args.geometry_proof is None,'terminate_body_ground_contact':TERMINATE_BODY_GROUND_CONTACT,
            'reward_profile':REWARD_PROFILE,'compared_raycast_sensors':gate['compared_raycast_sensors']})
        completed_preflight = None
        if getattr(self.args, 'reuse_completed_preflight', None) is not None:
            if self.args.reuse_verified_campaign is not None:
                raise ValueError('Choose exactly one explicit preflight reuse source')
            from src.experiment_control.preflight_reuse import verify_completed_preflight
            completed_preflight = verify_completed_preflight(ROOT, self.args.reuse_completed_preflight,
                self.args.audit_checkpoint, source_files=[ROOT/name for name in self.fingerprints],
                seed=self.args.seed, env_counts=self.args.env_counts, version=VERSION,
                contract_sha256=self.contract_sha)
            self.reused_artifacts.update(completed_preflight['immutable_artifacts_sha256'])
            self.state['reused_verified_stages'] = completed_preflight['reused_stages']
            write_json(self.output/'completed_preflight_reuse.json', completed_preflight)
        capacities=[]
        if completed_preflight is not None:
            capacities.extend(completed_preflight['capacities'])
        elif self.args.reuse_verified_campaign is not None:
            from src.experiment_control.verified_reuse import verify_reusable_campaign
            reused=verify_reusable_campaign(ROOT,self.args.reuse_verified_campaign,self.args.audit_checkpoint,current_version=VERSION)
            self.reused_artifacts.update(reused['immutable_artifacts_sha256'])
            capacities.append(reused['reused_capacity'])
            self.state['reused_verified_stages']=['precision_contract','policy_chain_probe','capacity_12288']
            write_json(self.output/'verified_reuse.json',reused);self.publish()
        else:
            self.run('precision_contract',[python,'-u','-m','scripts.benchmark_blind_locomotion_training','--mode','precision',
                '--num-envs','12288','--checkpoint',str(self.args.audit_checkpoint),
                '--output-dir',str(self.output/'precision_contract')],timeout_seconds=600)
            self.run('policy_chain_probe',[python,'-u','-m','scripts.benchmark_blind_locomotion_training','--mode','probe',
                '--num-envs','12288','--checkpoint',str(self.args.audit_checkpoint),
                '--output-dir',str(self.output/'policy_chain_probe'),'--seed',str(self.args.seed)])
        if completed_preflight is None:
            for count in self.args.env_counts:
                stage=f'capacity_{count}'
                self.run(stage,[python,'-u','-m','scripts.benchmark_blind_locomotion_training','--mode','capacity',
                    '--num-envs',str(count),'--output-dir',str(self.output/stage),'--seed',str(self.args.seed)])
                capacities.append(json.loads((self.output/stage/'result.json').read_text()))
        if any(c.get('terminate_body_ground_contact') is not TERMINATE_BODY_GROUND_CONTACT or
               c.get('seed')!=self.args.seed for c in capacities):
            raise RuntimeError('Complete-update capacity differs from the training recipe')
        selected=select_capacity(capacities);count=selected['num_envs']
        self.state['selected_num_envs']=count
        write_json(self.output/'capacity_selection.json',{'status':'passed','chosen_num_envs':count,'measurements':capacities,
            'caveat':'Changed batch size is a throughput intervention, not isolated causal proof for the reward objective; keep eight optimization batches fixed'})
        if completed_preflight is None:
            self.run('initial_state_admission',self.initial_state_command(count))
        else:
            import shutil
            shutil.copytree(completed_preflight['admission_directory'], self.output/'admission')
        admission=json.loads((self.output/'admission/result.json').read_text())
        if (admission['status']!='passed' or admission.get('terminate_body_ground_contact') is not TERMINATE_BODY_GROUND_CONTACT
            or 'body_ground_contact' not in admission['terminations'] or admission['body_ground_failed_episodes']<=0
            or admission['body_ground_nonfailures']!=0):
            raise RuntimeError('Initial-state or live body-ground failure admission failed')
        self.reused_artifacts[str(self.output/'admission/result.json')]=sha(self.output/'admission/result.json')
        if getattr(self.args,'initial_checkpoint',None) is not None:
            self.run('initial_checkpoint_validation',self.checkpoint_validation_command(
                self.args.initial_checkpoint,self.args.initial_completed_updates),gpu=False)
            write_json(self.output/'initial_checkpoint_migration.json',self.initial_migration)
        self.state.update(preflight_complete=True);self.publish()
        recipe_tag=f'body-ground-{REWARD_PROFILE.replace("_","-")}'
        configuration_id=f'{VERSION}-{recipe_tag}-env{count}-mb8'
        configs=self.ledger.setdefault('candidate_configurations',[])
        if configuration_id not in configs:
            if not candidate_capacity_available(len(configs), self.contract['limits']['major_candidate_training_configurations']):
                raise BudgetExceeded('Candidate configuration budget exhausted')
            configs.append(configuration_id)
        name=f'Go2-HIM-LP-ACRL-{VERSION}-{recipe_tag}-size128-t0.1-env{count}-seed{self.args.seed}'
        checkpoint=getattr(self.args,'initial_checkpoint',None)
        for target in MILESTONES:
            stage=self.output/f'train_{target}';stage.mkdir()
            command=training_command(python,ROOT,stage,target,name,num_envs=count,seed=self.args.seed,checkpoint=checkpoint)
            self.run(f'train_{target}',command,timeout_seconds=min(100*3600,self.args.max_wall_hours*3600))
            directory=Path(json.loads((stage/'run_directory.json').read_text())['run_dir'])
            validate_runtime_provenance(json.loads((directory/'params/runtime_rank0.json').read_text()))
            checkpoint=directory/f'model_{target-1}.pt'
            self.run(f'checkpoint_{target}',self.checkpoint_validation_command(checkpoint,target),gpu=False)
            event=json.loads((directory/'checkpoint_complete.json').read_text())
            if (event['completed_updates']!=target or event['sha256']!=sha(checkpoint) or
                not event['nan_guard_enabled'] or event['guard_class']!='TrainingNanGuard'):
                raise RuntimeError('Durable checkpoint/NaN diagnostics event differs')
            self.state.update(completed_updates=target,checkpoint=str(checkpoint),startup_verified=True);self.publish()
            result=self.benchmark(target,checkpoint,20261010)
            entry={'completed_updates':target,'checkpoint':str(checkpoint),'assessment':result}
            auxiliary=self.capture_auxiliary(target,checkpoint,count)
            if auxiliary is not None:entry['full_auxiliary_audit']=auxiliary
            # Independent evaluation seed is compulsory at every mature node;
            # never interpret it as an independent training run.
            if target>=10001 or result['numerical_thresholds_passed']:
                entry['second_evaluation_seed']=self.benchmark(target,checkpoint,20261110)
            actuation=self.capture_actuation(target,checkpoint,result['directory'])
            if actuation is not None:entry['actuation_audit']=actuation
            if self.review_posture_progress(entry):return
            if result['numerical_thresholds_passed'] and entry['second_evaluation_seed']['numerical_thresholds_passed']:
                full=self.benchmark(target,checkpoint,20261010,formal=True)
                self.state.update(status='needs_diagnosis',stage='single_training_seed_confirmation_complete',
                    formal_single_seed=full,reason='Schedule other independent training seeds if passed; single seed cannot complete native goal',finished=now())
                self.publish();return
            review=plateau_review(self.state['stages'])
            if review is not None:
                self.state.update(review,finished=now())
                self.publish();return
        self.state.update(status='complete_budget_exhausted',stage='successful_update_limit',
            reason='30001 updates; performance goal not met unless independent formal evidence says otherwise',finished=now());self.publish()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--contract',type=Path,required=True)
    p.add_argument('--ledger',type=Path,required=True)
    p.add_argument('--geometry-proof',type=Path,help='Reuse only a source-identical proof with the same failure rule; default run a fresh proof')
    p.add_argument('--audit-checkpoint',type=Path,required=True)
    p.add_argument('--initial-checkpoint',type=Path,help='Explicit migrated curriculum checkpoint; never implicitly discard old score windows')
    p.add_argument('--initial-checkpoint-receipt',type=Path,help='CPU-verified parent, learned-state and curriculum score migration proof')
    p.add_argument('--initial-completed-updates',type=int,default=0)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--env-counts',type=int,nargs='+',default=[12288,24576,32768])
    p.add_argument('--posture-reference',type=Path,required=True,help='Reviewed original-backend physical evidence and mandatory bounded posture/tracking review')
    p.add_argument('--reuse-verified-campaign',type=Path,help='Explicit source-identical passed pretraining evidence; never retry/fallback on invalid evidence')
    p.add_argument('--reuse-completed-preflight',type=Path,
        help='Explicitly reuse all passed pretraining gates after a control-only CPU validator repair; all identities are rechecked')
    p.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    p.add_argument('--capture-auxiliary-at',type=int,nargs='*',choices=MILESTONES,default=[],
        help='Opt-in evidence-only capture/CPU replay after these frozen evaluation nodes; default no captures')
    p.add_argument('--capture-actuation-at',type=int,nargs='*',choices=MILESTONES,default=[],
        help='Opt-in passive native actuation diagnostic after frozen evaluation; default no capture')
    p.add_argument('--max-wall-hours',type=float,default=116.)
    args=p.parse_args()
    if any(n<12288 for n in args.env_counts) or len(set(args.env_counts))!=len(args.env_counts):
        raise ValueError('Distinct explicit counts >=12288 required')
    require_server_workspace(ROOT)
    campaign=Campaign(args)
    def interrupted(signum,frame):raise RuntimeError(f'Signal {signum}; preserve evidence, no blind restart')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    # Both locks are held across children, including CPU verification intervals.
    with GPU_LOCK.open('a') as gpu, args.ledger.with_suffix('.lock').open('a') as budget:
        fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(budget,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:campaign.execute()
        except BaseException as error:
            campaign.stop_child()
            status=('paused_user' if isinstance(error,UserHold) and 'PAUSE' in str(error) else
                    'stopped_user' if isinstance(error,UserHold) else
                    'stopped_budget' if isinstance(error,BudgetExceeded) else 'failed')
            campaign.state.update(status=status,error=repr(error),finished=now());campaign.publish();raise

if __name__=='__main__':main()
