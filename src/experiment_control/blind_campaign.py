"""CPU-only v2 campaign command/decision contracts, separate from frozen evaluator."""
from pathlib import Path
import math
from src.experiment_control.blind_training import REWARD_PROFILE, TERMINATE_BODY_GROUND_CONTACT

from src.experiment_control.him_interface_recipe import ACTION_CLIP, MILESTONES, USE_EPTE_SCORE, VERSION


def training_command(python, root, stage, target, name, *, num_envs, seed=42, checkpoint=None):
    if type(num_envs) is not int or num_envs<12288:
        raise ValueError('Do not reduce the authorized parallel training scale')
    if type(target) is not int or not 1<=target<=30001:
        raise ValueError('Successful update cap is 30001')
    if seed not in (42,43,44):raise ValueError('Unregistered training seed')
    root,stage=Path(root),Path(stage)
    command=[str(python),'-u','-m','scripts.train','Unitree-Go2-HIM-LP-ACRL',
        '--reward-profile',REWARD_PROFILE,'--env.scene.num-envs',str(num_envs),
        '--env.terminate-body-ground-contact',str(TERMINATE_BODY_GROUND_CONTACT),
        '--env.lp-acrl.terrain-representation','bank','--env.lp-acrl.patch-size','128',
        '--env.lp-acrl.temperature','0.1','--env.lp-acrl.use-epte-sp',str(USE_EPTE_SCORE),
        '--agent.clip-actions',str(ACTION_CLIP),
        '--env.lp-acrl.sampling','adaptive','--env.lp-acrl.command-profile','tracking_v1_1',
        '--env.lp-acrl.initial-state-profile','terrain_poses_v1','--env.lp-acrl.episode-return-scale','40',
        '--env.scene.terrain.terrain-generator.seed',str(seed),'--env.sim.broadphase','nxn',
        '--total-iterations',str(target),'--agent.max-iterations','30001','--agent.seed',str(seed),
        '--agent.algorithm.num-mini-batches','8','--agent.algorithm.num-learning-epochs','5',
        '--agent.num-steps-per-env','24','--agent.run-name',name,'--agent.experiment-name','go2_him',
        '--agent.logger','tensorboard','--agent.resume',str(checkpoint is not None),
        '--enable-nan-guard','True','--env.sim.nan-guard.buffer-size','200',
        '--env.sim.nan-guard.max-envs-to-dump','5','--env.sim.nan-guard.output-dir',str(root/'artifacts/nan_debug'/name),
        '--log-root',str(root/'logs/rsl_rl'),'--run-directory-file',str(stage/'run_directory.json'),
        '--skip-git-snapshot','True']
    if checkpoint is not None:command+=['--checkpoint-file',str(checkpoint)]
    return command


def select_capacity(results):
    if not results:raise ValueError('No measured cases')
    for r in results:
        if (r['status']!='passed' or r['num_envs']<12288 or r['rollout_steps']!=24 or
            r['optimizer_epochs']!=5 or r['minibatches']!=8 or not r['all_sensors_and_diagnostics']):
            raise ValueError('Every complete-update capacity case must pass unchanged training gates')
        if not math.isfinite(r['environment_steps_per_second']) or r['environment_steps_per_second']<=0:
            raise ValueError('Invalid measured throughput')
    return max(results,key=lambda r:r['environment_steps_per_second'])


def engineering_plateau(stages, *, assessment_key='assessment'):
    """Use the scalar error from the persisted benchmark assessment schema."""
    recent=[s for s in stages if s['completed_updates']>=10001][-3:]
    if len(recent)<3:return False
    if any(b['completed_updates']-a['completed_updates']<2000 for a,b in zip(recent,recent[1:])):
        return False
    errors=[s[assessment_key]['macro']['linear_error']['error'] for s in recent]
    if (any(type(e) not in (int,float) or not math.isfinite(e) or e<0 for e in errors) or errors[0]<=0):
        raise ValueError('Invalid plateau metrics')
    return (errors[0]-min(errors))/errors[0]<.02


def plateau_review(stages):
    if not engineering_plateau(stages):
        return None
    return {'status':'needs_diagnosis','stage':'engineering_plateau_review',
            'reason':'Three >=10001 nodes with <2% best XY gain; review controlled candidates, not a theoretical limit',
            'second_seed_supports_plateau':engineering_plateau(stages, assessment_key='second_evaluation_seed')}
