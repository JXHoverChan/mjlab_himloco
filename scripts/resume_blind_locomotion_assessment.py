"""Complete a reviewed failed assessment from a finished checkpoint, without training.

Keeps the predecessor immutable. Reuses its completed tracking assessment only
when all artifact bytes verify. Policy/physics/training changes are not admitted;
a separately reviewed diagnostic correction and a version-label change are.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
from scripts.run_lp_acrl_cycle import sha, write_json, now, validate_runtime_provenance
from scripts.run_blind_locomotion_campaign import Campaign, BudgetExceeded, UserHold, campaign_source_paths
from src.experiment_control.blind_campaign import VERSION
from src.experiment_control.paper_tracking_goal import assess_benchmark
from src.experiment_control.server_runtime import GPU_LOCK, require_server_workspace


def validate_review(review, root, *, process_alive=lambda pid: Path(f'/proc/{pid}').exists()):
    if review.get('schema') != 'blind-assessment-recovery-v1':
        raise ValueError('Explicit assessment-only recovery review required')
    previous_path = Path(review['previous_state'])
    previous = json.loads(previous_path.read_text())
    updates = previous.get('completed_updates')
    if (previous.get('status') != 'failed' or type(updates) is not int or updates < 1
        or previous.get('stage') != f'posture_{updates}'
        or previous.get('child_pid') is not None or process_alive(previous['driver_pid'])
        or previous.get('preflight_complete') is not True or previous.get('startup_verified') is not True):
        raise ValueError('Require a stopped assessment failure after successful training')
    if any((previous_path.parent/name).exists() for name in ('PAUSE', 'STOP')):
        raise ValueError('User hold forbids recovery')
    exits = previous['exit_codes']
    required_stages = ('train_'+str(updates), 'checkpoint_'+str(updates),
                       f'eval_{updates}_seed20261010', f'eval_{updates}_seed20261010_verify')
    if any(exits.get(name) != 0 for name in required_stages) or exits.get(f'posture_{updates}') in (None, 0):
        raise ValueError('Finished training, checkpoint and verified first assessment required')
    if (review['completed_updates'] != updates or review['seed'] != previous['seed']
        or review['num_envs'] != previous['selected_num_envs']
        or type(review['num_envs']) is not int or review['num_envs'] < 12288
        or review['checkpoint'] != previous['checkpoint']):
        raise ValueError('Retain successful updates, checkpoint, training seed and parallel count')
    if not math.isfinite(review['max_wall_hours']) or review['max_wall_hours'] <= 0:
        raise ValueError('Require a finite bounded assessment')
    checkpoint = Path(review['checkpoint'])
    if checkpoint.name != f'model_{updates-1}.pt' or sha(checkpoint) != review['checkpoint_sha256']:
        raise ValueError('Completed checkpoint identity differs')
    required = {str(previous_path), str(checkpoint), review['previous_source_manifest'],
        review['posture_reference'], review['initial_state_proof'],
        str(checkpoint.parent/'params/agent.yaml'), str(checkpoint.parent/'params/env.yaml'),
        str(previous_path.parent/f'posture_{updates}.log')}
    artifacts = review['bound_artifacts_sha256']
    if not required <= artifacts.keys():
        raise ValueError('Missing immutable recovery evidence')
    for name, digest in artifacts.items():
        if sha(name) != digest:
            raise ValueError('Recovery evidence changed: '+name)
    old_root = Path(previous['source_root'])
    old_hashes = json.loads(Path(review['previous_source_manifest']).read_text())
    changes = review['reviewed_source_changes']
    if set(changes) != {'scripts/diagnose_flat_posture.py', 'src/experiment_control/him_interface_recipe.py'}:
        raise ValueError('Only reviewed posture worker and version-label changes admitted')
    for relative, digest in old_hashes.items():
        if Path(relative).is_absolute() or '..' in Path(relative).parts:
            raise ValueError('Invalid predecessor source path')
        if (sha(old_root/relative) != digest
            or sha(previous_path.parent/'source_at_launch'/relative) != digest):
            raise ValueError('Frozen predecessor source changed: '+relative)
        current = sha(Path(root)/relative)
        if relative in changes:
            item = changes[relative]
            if item['previous_sha256'] != digest or item['new_sha256'] != current or not item['reason']:
                raise ValueError('Reviewed source delta differs: '+relative)
        elif current != digest:
            raise ValueError('Unreviewed numerical/control source change: '+relative)
    label = 'src/experiment_control/him_interface_recipe.py'
    old_recipe = (old_root/label).read_text()
    if (Path(root)/label).read_text() != old_recipe.replace(
            f"VERSION = '{previous['version']}'", f"VERSION = '{review['version']}'", 1):
        raise ValueError('Assessment recovery cannot change training recipe')
    ledger = json.loads(Path(review['ledger']).read_text())
    if any(j['status'] == 'running' for j in ledger['jobs']):
        raise ValueError('Unresolved GPU reservation')
    if review['configuration_id'] not in ledger['candidate_configurations']:
        raise ValueError('Recovery cannot charge or substitute a new training candidate')
    return previous


class AssessmentRecovery(Campaign):
    def execute(self):
        review = json.loads(self.args.review.read_text())
        previous = validate_review(review, ROOT)
        self.initialize()
        # initialize() has no training admission here. Inventory the diagnostic
        # closure as well, before launching any worker under the common guard.
        paths = set(campaign_source_paths(capture_posture=True)) | {Path(__file__)}
        for path in paths:
            relative = str(path.relative_to(ROOT))
            self.fingerprints[relative] = sha(path)
            snapshot = self.output/'source_at_launch'/relative
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes(path.read_bytes())
        write_json(self.output/'source_hashes.json', self.fingerprints)
        reference = json.loads(Path(review['posture_reference']).read_text())
        self.posture_reference = reference
        self.reused_artifacts.update(reference['immutable_artifacts_sha256'])
        self.reused_artifacts.update(review['bound_artifacts_sha256'])
        self.reused_artifacts[str(self.args.review.resolve())] = sha(self.args.review)
        for relative, digest in json.loads(Path(review['previous_source_manifest']).read_text()).items():
            self.reused_artifacts[str(Path(previous['source_root'])/relative)] = digest
        target = review['completed_updates']; checkpoint = Path(review['checkpoint'])
        self.state.update(completed_updates=target, checkpoint=str(checkpoint),
            selected_num_envs=review['num_envs'], preflight_complete=True, startup_verified=True,
            inherited_successful_updates=target, new_successful_updates=0,
            previous_state=review['previous_state'], training_started=False,
            training_continuation_admitted=False, assessment_only_recovery=True)
        write_json(self.output/'plan.json', {'version':VERSION, 'kind':'reviewed-assessment-only-recovery',
            'completed_updates':target, 'checkpoint':str(checkpoint),
            'checkpoint_sha256':review['checkpoint_sha256'], 'no_training':True,
            'new_candidate_charged':False, 'previous_state':review['previous_state'],
            'evaluation_seeds':[20261010,20261110], 'posture_groups':28,
            'contract_sha256':self.contract_sha, 'review':str(self.args.review)})
        self.publish(); self.guard()
        self.run(f'checkpoint_{target}', [sys.executable,'-m','scripts.run_lp_acrl_cycle',
            'validate-checkpoint',str(checkpoint),'--expected',str(target),'--mini-batches','8',
            '--initial-state-proof',review['initial_state_proof'],
            '--curriculum-score',review['curriculum_score']],gpu=False)
        first_directory = Path(review['first_tracking_directory'])
        first = assess_benchmark(self.contract, first_directory)
        if first['checkpoint']['sha256'] != sha(checkpoint) or first['evaluation_seed'] != 20261010:
            raise ValueError('First assessment does not evaluate the completed checkpoint')
        validate_runtime_provenance(json.loads((first_directory/'runtime.json').read_text()))
        write_json(self.output/f'eval_{target}_seed20261010_assessment.json',first)
        self.measure_posture(target,checkpoint)
        second = self.benchmark(target,checkpoint,20261110)
        record = self.state['posture_assessments'][str(target)]
        self.state['stages'].append(dict(completed_updates=target, checkpoint=str(checkpoint),
            assessment=first, second_evaluation_seed=second, posture_assessment=record,
            reused_verified_first_assessment=str(first_directory)))
        self.state.update(status='needs_diagnosis',stage='assessment_recovery_review',finished=now(),
            reason='Complete both tracking seeds and onset-inclusive posture; review before further training')
        self.publish()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--preflight-only',action='store_true')
    args=p.parse_args(); require_server_workspace(ROOT)
    review=json.loads(args.review.read_text()); validate_review(review,ROOT)
    if review['version'] != VERSION:
        raise ValueError('Reviewed source version differs')
    if args.preflight_only:
        print(json.dumps({'status':'passed','version':VERSION,'no_training':True,'gpu_used':False,
                          'completed_updates':review['completed_updates']})); return
    args.contract=Path(review['contract']); args.ledger=Path(review['ledger'])
    args.seed=review['seed']; args.env_counts=[review['num_envs']]
    args.posture_reference=None; args.capture_actuation_at=[]; args.capture_auxiliary_at=[]
    args.max_wall_hours=review['max_wall_hours']; args.baseline=Path(review['baseline'])
    args.reference=Path(review['reference'])
    campaign=AssessmentRecovery(args)
    def interrupted(signum,frame):
        raise RuntimeError(f'Signal {signum}; preserve evidence, no automatic retry')
    signal.signal(signal.SIGTERM,interrupted); signal.signal(signal.SIGINT,interrupted)
    with GPU_LOCK.open('a') as gpu,args.ledger.with_suffix('.lock').open('a') as budget:
        fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(budget,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: campaign.execute()
        except BaseException as error:
            campaign.stop_child()
            status='paused_user' if isinstance(error,UserHold) else 'stopped_budget' if isinstance(error,BudgetExceeded) else 'failed'
            campaign.state.update(status=status,error=repr(error),finished=now());campaign.publish();raise


if __name__=='__main__': main()
