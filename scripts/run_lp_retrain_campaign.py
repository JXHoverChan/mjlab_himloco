"""One server-only 1.6 admission -> fresh train/evaluate campaign.

A process supervisor, not another model or an automatic hyperparameter search.
Numerical, semantic, dependency and child failures stop; no silent retries.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from scripts.run_lp_acrl_cycle import (ROOT, source_paths, sha, write_json, now,
                                      validate_selected_runtime, training_command)


class Campaign:
    def __init__(self, args):
        self.args=args
        self.output=args.output_dir.resolve()
        self.started=time.monotonic()
        self.child=None
        self.owns_output=False
        self.owns_ledger=False
        self.gpu_lease=None
        self.ledger_path=Path(getattr(args,'goal_ledger',self.output.parent/'goal_budget.json'))
        self.ledger={'objective_sha256':getattr(args,'objective_sha256','unit-test'),
                     'preflight_elapsed_seconds':0.,'formal_elapsed_seconds':0.,'formal_runs_started':0,
                     'attempts':[]}
        self.prior_preflight=0.
        self.formal_started=None
        self.env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','HIMLOCO_RUNTIME_CONFIG','WARP_CACHE_PATH')}
        self.env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
        self.state={'status':'running','started':now(),'stage':'initializing','driver_pid':os.getpid(),
                    'completed_updates':0,'stages':[],'version':'1.6','preflight_updates':0,
                    'preflight_wall_limit_hours':4.,'formal_wall_limit_hours':36.,
                    'formal_update_limit':10001,'formal_runs_started':0,'infrastructure_recoveries':0,
                    'context_date':'2026-11-10','host_clock_is_observed_not_rewritten':True}

    def publish(self):
        self.state.update(heartbeat=now(),elapsed_seconds=time.monotonic()-self.started)
        if self.formal_started is None:
            self.ledger['preflight_elapsed_seconds']=self.prior_preflight+time.monotonic()-self.started
        else:
            self.ledger['formal_elapsed_seconds']=time.monotonic()-self.formal_started
        self.state['goal_budget']=dict(self.ledger)
        write_json(self.output/'state.json',self.state)
        if self.owns_ledger:write_json(self.ledger_path,self.ledger)

    def guard(self, preflight):
        validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
        for relative,expected in self.fingerprints.items():
            if sha(ROOT/relative)!=expected:
                raise RuntimeError(f'Frozen source changed: {relative}')
        for filename in ('PAUSE','STOP'):
            if (self.output/filename).exists():
                raise RuntimeError(f'Explicit {filename}; no automatic resume')
        if preflight and self.prior_preflight+time.monotonic()-self.started > 4*3600:
            raise TimeoutError('4-hour admission budget reached')
        if time.monotonic()-self.started > 40*3600:
            raise TimeoutError('Combined 40-hour campaign budget reached')

    def run(self, stage, command, *, preflight=True, cpu=False, limit_hours=1):
        self.guard(preflight)
        if not cpu:
            active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
            if active:raise RuntimeError(f'GPU occupied; no competing launch: {active}')
        write_json(self.output/(stage+'.command.json'),{'argv':command,'cwd':str(ROOT),'time':now()})
        env=dict(self.env)
        if cpu:env['CUDA_VISIBLE_DEVICES']=''
        with (self.output/(stage+'.log')).open('x') as log:
            self.child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            self.state.update(stage=stage,child_pid=self.child.pid);self.publish()
            started=time.monotonic()
            while self.child.poll() is None:
                self.guard(preflight)
                if time.monotonic()-started > limit_hours*3600:raise TimeoutError(f'{stage} time limit')
                if not preflight:
                    cycle=self.output/'cycle/state.json'
                    if cycle.exists():
                        c=json.loads(cycle.read_text())
                        self.state.update(cycle_status=c['status'],cycle_stage=c.get('stage'),
                          completed_updates=c.get('completed_updates',0),stages=c.get('stages',[]),
                          startup_verified=c.get('startup_verified',False),formal_state=str(cycle))
                self.publish()
                time.sleep(15)
            code=self.child.wait();self.child=None
        self.state.update(child_pid=None)
        self.state.setdefault('exit_codes',{})[stage]=code;self.publish()
        if code:raise RuntimeError(f'{stage} exited {code}; inspect {stage}.log; no automatic retry')

    def reserve_short_training(self, updates):
        """Debit a whole admission target before launch, including failed attempts."""
        if type(updates) is not int or not 1 <= updates <= 101:
            raise ValueError('Each admission may request 1..101 short updates')
        if self.ledger['formal_runs_started']:
            raise RuntimeError('No new short admission after the single formal allocation')
        attempt=self.ledger['attempts'][-1]
        if 'short_training_update_target_debit' in attempt:
            raise RuntimeError('This admission already reserved short training')
        attempt['short_training_update_target_debit']=updates
        self.ledger['preflight_update_target_debit']=self.ledger.get('preflight_update_target_debit',0)+updates
        self.state['preflight_update_target_debit']=self.ledger['preflight_update_target_debit']
        self.publish()

    def execute(self):
        if self.output.exists():raise FileExistsError('Campaign state already exists; inspect, do not duplicate')
        self.output.mkdir(parents=True)
        self.owns_output=True
        if self.ledger_path.exists():
            ledger=json.loads(self.ledger_path.read_text())
            if ledger.get('objective_sha256')!=self.ledger['objective_sha256']:
                raise RuntimeError('Budget ledger belongs to a different goal')
            if ledger.get('attempts') and ledger['attempts'][-1].get('status')=='running':
                raise RuntimeError('Previous attempt unresolved: audit live processes and lost resource costs before another admission')
            if ledger.get('formal_runs_started',0)>0:
                raise RuntimeError('The single formal-run allocation is already spent; no second fresh run')
            self.ledger=ledger
            self.prior_preflight=ledger['preflight_elapsed_seconds']
        self.owns_ledger=True
        self.ledger['attempts'].append({'output':str(self.output),'started':now(),'pid':os.getpid(),'status':'running'})
        self.fingerprints={str(p.relative_to(ROOT)):sha(p) for p in source_paths()}
        write_json(self.output/'source_hashes.json',self.fingerprints)
        for relative in self.fingerprints:
            p=self.output/'source_at_launch'/relative;p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes((ROOT/relative).read_bytes())
        write_json(self.output/'plan.json',{'targets':{'xy_m_s':.24,'yaw_rad_s':.07,'survival':.985,'epte_sp':.255},
          'baseline':str(self.args.baseline),'reference':str(self.args.reference),
          'changes':['terrain_poses_v1: all commands share 256 seeded, collision-verified XY/yaw poses per terrain resource',
                     'planar_v3: only XY tracking changed from baseline_v2 to isotropic std=.5',
                     'signed adjacent-window progress of full physical episode return / 40; temperature=.1',
                     '12288 environments, rollout24, 5 epochs, 8 minibatches, HIM LR follows PPO'],
          'milestones':[501,2001,5401,8701,10001],'confirmation_seed':20261110,
          'ordinary_benchmark_seed':20261010,'preflight_max_wall_hours':4.,'formal_max_wall_hours':36.,
          'max_formal_runs':1,'formal_updates_max':10001,'preflight_updates_max_per_attempt':101,
          'preflight_update_accounting':'Every attempted short train is charged before launch; failed admission costs remain in the shared ledger',
          'pause':'explicit PAUSE file or user request; no automatic override',
          'stop':['NaN/Inf or invalid evidence/source/dependency','child failed; no automatic retry',
                  'all four metrics dominated at next milestone','two milestone intervals >=5401 without 1% gain on any metric',
                  'all targets independently confirmed','10001 updates or wall budget'],
          'failure_policy':'Diagnosis notification only. At most one explicitly evidenced infrastructure recovery may be authorized after auditing lost-update debit; zero blind retries.',
          'source_sha256':self.fingerprints})
        self.publish()
        python=sys.executable
        proof=self.output/'terrain_gate/result.json'
        self.run('geometry_gate',[python,'-u','-m','scripts.check_terrain_bank','--output-dir',str(proof.parent),
          '--patch-size','128','--levels','10','--steps','32','--episode-length-s','.8'],limit_hours=2)
        self.run('initial_states_admission',[python,'-u','-m','scripts.check_lp_initial_states',
          '--output-dir',str(self.output/'admission'),'--num-envs','12288','--steps','240'],limit_hours=1.5)
        admission=json.loads((self.output/'admission/result.json').read_text())
        if admission['status']!='passed':raise RuntimeError('Initial-state admission did not pass')
        short=self.output/'short_train';short.mkdir()
        name='Go2-HIM-LP-ACRL-1.6-admission-only-planarv3-env12288'
        self.reserve_short_training(101)
        self.run('short_train',training_command(python,short,101,name,num_envs=12288,
          terrain_representation='bank',recipe='planar_v3'),limit_hours=1)
        directory=Path(json.loads((short/'run_directory.json').read_text())['run_dir'])
        self.run('short_checkpoint',[python,'-m','scripts.run_lp_acrl_cycle','validate-checkpoint',
          str(directory/'model_100.pt'),'--expected','101','--mini-batches','8',
          '--initial-state-proof',str(self.output/'admission/result.json')],cpu=True,limit_hours=.1)
        self.ledger['formal_runs_started']+=1
        self.publish()  # charge the full admission attempt before switching phase
        self.formal_started=time.monotonic()
        self.state.update(preflight_updates=101,preflight_complete=True,
          preflight_elapsed_seconds=time.monotonic()-self.started,formal_runs_started=1)
        self.publish()
        if self.gpu_lease is not None:
            fcntl.flock(self.gpu_lease,fcntl.LOCK_UN)
        command=[python,'-u','-m','scripts.run_lp_acrl_cycle','run','--output-dir',str(self.output/'cycle'),
          '--run-name','Go2-HIM-LP-ACRL-1.6-r6-planarv3-return-terrainposes-size128-t0.1-env12288',
          '--baseline',str(self.args.baseline),'--reference',str(self.args.reference),
          '--recipe','planar_v3','--terrain-representation','bank','--terrain-validation-result',str(proof),
          '--initial-state-validation-result',str(self.output/'admission/result.json'),
          '--num-envs','12288','--total','10001','--milestones','501','2001','5401','8701','--max-wall-hours','36']
        self.run('formal_cycle',command,preflight=False,limit_hours=36.1)
        c=json.loads((self.output/'cycle/state.json').read_text())
        self.ledger['attempts'][-1].update(status=c['status'],finished=now())
        self.state.update(status=c['status'],stage='finished',formal_state=str(self.output/'cycle/state.json'),
          completed_updates=c['completed_updates'],stages=c['stages'],finished=now())
        self.publish()

    def cleanup(self, error):
        if self.child is not None and self.child.poll() is None:
            os.killpg(self.child.pid,signal.SIGTERM)
            try:self.child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid,signal.SIGKILL);self.child.wait()
        if self.owns_output:
            status=('paused_user' if (self.output/'PAUSE').exists() else
                    'stopped_user' if (self.output/'STOP').exists() else
                    'stopped_budget' if isinstance(error,TimeoutError) else 'failed')
            if self.owns_ledger:self.ledger['attempts'][-1].update(status=status,error=repr(error),finished=now())
            self.state.update(status=status,error=repr(error),child_pid=None,finished=now());self.publish()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--goal-ledger',type=Path,required=True)
    p.add_argument('--objective-sha256',required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    args=p.parse_args()
    if str(ROOT)!='/XYFS02/HDD_POOL/sysu_pww/sysu_pww_2/jxchen/himloco':
        raise RuntimeError('No local GPU execution is permitted')
    if len(args.objective_sha256)!=64 or any(c not in '0123456789abcdef' for c in args.objective_sha256):
        raise ValueError('Goal objective SHA256 is required, not a run-name guess')
    args.goal_ledger=args.goal_ledger.resolve()
    args.goal_ledger.parent.mkdir(parents=True,exist_ok=True)
    args.baseline=args.baseline.resolve(strict=True);args.reference=args.reference.resolve(strict=True)
    lock_path=ROOT/'artifacts/experiment/.lp_acrl_cycle_gpu0.lock'
    # Holding the GPU lease across preflight is necessary. Release immediately
    # before the child cycle takes the same lock; GPU occupancy remains checked.
    campaign=Campaign(args)
    def terminate(signum,frame):raise RuntimeError(f'Campaign signal {signum}')
    signal.signal(signal.SIGTERM,terminate)
    with (ROOT/'artifacts/experiment/.lp_acrl_campaign_gpu0.lock').open('a') as lock, lock_path.open('a') as gpu_lease:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(gpu_lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        campaign.gpu_lease=gpu_lease
        try:campaign.execute()
        except BaseException as error:campaign.cleanup(error);raise


if __name__=='__main__':main()
