"""Serialize and budget one original-backend posture diagnosis after a quality hold."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys

ROOT=Path(__file__).resolve().parents[1]
from scripts.run_blind_locomotion_campaign import Campaign,BudgetExceeded,UserHold
from src.experiment_control.server_runtime import GPU_LOCK,require_server_workspace
from scripts.run_lp_acrl_cycle import now,sha,write_json
from src.experiment_control.posture_probe import admit_quality_hold


class PostureProbe(Campaign):
    def execute(self):
        self.initialize()
        args=self.args
        state=json.loads(args.previous_state.read_text())
        receipt=json.loads((args.cpu_reference/'controller_stop_receipt.json').read_text())
        quality=json.loads((args.cpu_reference/'posture_quality_16001.json').read_text())
        hold=any((p/name).exists() for p in (args.previous_state.parent,args.contract.parent)
                 for name in ('PAUSE','STOP'))
        checkpoint=Path(admit_quality_hold(state,receipt,quality,
            driver_alive=Path(f"/proc/{state['driver_pid']}").exists(),
            child_alive=state.get('child_pid') is not None and Path(f"/proc/{state['child_pid']}").exists(),
            user_hold=hold))
        if args.num_envs!=state['selected_num_envs'] or sha(checkpoint)!=quality['checkpoint_sha256']:
            raise ValueError('Probe must retain original batch and completed checkpoint')
        extra=('scripts/diagnose_flat_posture.py','scripts/run_posture_backend_probe.py',
               'sim2sim/__init__.py','sim2sim/snapshot.py')
        for name in extra:
            path=ROOT/name
            self.fingerprints[name]=sha(path)
            target=self.output/'source_at_launch'/name;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(path.read_bytes())
        write_json(self.output/'source_hashes.json',self.fingerprints)
        old_root=Path(state['source_root'])
        old_fingerprints=json.loads((args.previous_state.parent/'source_hashes.json').read_text())
        self.reused_artifacts.update({str(old_root/name):digest for name,digest in old_fingerprints.items()})
        for path in (args.previous_state,args.cpu_reference/'controller_stop_receipt.json',
                     args.cpu_reference/'controller_quality_decision.json',args.cpu_reference/'posture_quality_16001.json',
                     args.cpu_reference/'native_posture_16001/manifest.json',args.cpu_reference/'native_posture_16001/SHA256.json',
                     args.cpu_reference/'diagnostic_bundle_16001/manifest.json',checkpoint):
            self.reused_artifacts[str(path)]=sha(path)
        source_hashes=json.loads((args.cpu_reference/'native_posture_16001/SHA256.json').read_text())
        for name,digest in source_hashes.items():
            self.reused_artifacts[str(args.cpu_reference/'native_posture_16001'/name)]=digest
        self.state.update(version='2.11-posture-diagnosis',reference_completed_updates=state['completed_updates'],
            checkpoint=str(checkpoint),purpose='nominal original-backend posture and saved contact-clock diagnosis')
        write_json(self.output/'plan.json',{'kind':'original-backend-nominal-posture','version':'2.11-posture-diagnosis',
            'num_envs':args.num_envs,'groups':28,'steps':1000,'physics_substeps':4000,
            'checkpoint':str(checkpoint),'checkpoint_sha256':quality['checkpoint_sha256'],
            'previous_state':str(args.previous_state),'cpu_reference':str(args.cpu_reference),
            'contract_sha256':self.contract_sha,'training_started':False,'original_tracking_benchmark_changed':False})
        self.publish()
        self.run('nominal_posture',[sys.executable,'-u','-m','scripts.diagnose_flat_posture',
            '--checkpoint',str(checkpoint),'--cpu-reference',str(args.cpu_reference),
            '--output-dir',str(self.output/'nominal_posture'),'--ledger',str(args.ledger),
            '--stage','nominal_posture','--num-envs',str(args.num_envs)],timeout_seconds=1200)
        result=json.loads((self.output/'nominal_posture/posture_quality.json').read_text())
        if (result['checkpoint_sha256']!=quality['checkpoint_sha256'] or result['num_envs']!=args.num_envs
            or result['nan_guard_class']!='TrainingNanGuard' or result['policy_unchanged'] is not True):
            raise RuntimeError('Numerical/provenance or checkpoint contract differs')
        self.state.update(status='needs_diagnosis',stage='posture_backend_review',posture_result=result,
            finished=now(),reason='Review original-backend posture and contact clocks before admitting changed training')
        self.publish()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('output-dir','contract','ledger','previous-state','cpu-reference'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=16384)
    args=p.parse_args()
    args.seed=42;args.env_counts=[args.num_envs];args.capture_actuation_at=[];args.capture_auxiliary_at=[]
    args.max_wall_hours=1.
    require_server_workspace(ROOT)
    campaign=PostureProbe(args)
    def interrupted(signum,frame):raise RuntimeError(f'Signal {signum}; preserve diagnostic evidence')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    with GPU_LOCK.open('a') as gpu,args.ledger.with_suffix('.lock').open('a') as budget:
        fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(budget,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:campaign.execute()
        except BaseException as error:
            campaign.stop_child()
            status=('paused_user' if isinstance(error,UserHold) else 'stopped_budget' if isinstance(error,BudgetExceeded) else 'failed')
            campaign.state.update(status=status,error=repr(error),finished=now());campaign.publish();raise


if __name__=='__main__':main()
