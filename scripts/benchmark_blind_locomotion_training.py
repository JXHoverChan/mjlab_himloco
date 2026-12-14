"""Server-only v2.0 complete-update throughput and observational policy-chain audit.

Capacity cases keep the real 24-step rollout, five PPO/HIM epochs, eight batches,
all scans and numerical diagnostics. The audit does not intervene in simulator or
policy state; its saved real histories can be recomputed on the server CPU.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[1]


def write(path, obj):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');temp.replace(path)


def run(args):
    from src.experiment_control.server_runtime import require_server_workspace
    require_server_workspace(ROOT)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    from src.experiment_control.blind_training import create_runner
    from rsl_rl.utils import check_nan
    from rsl_rl.utils.log_writer import LogWriter

    class MemoryWriter(LogWriter):
        def add_scalar(self,tag,scalar_value,global_step):
            raise RuntimeError('Throughput worker does not write training summaries')
    from tensordict import TensorDict
    import numpy as np
    import torch
    record={'status':'initializing','mode':args.mode,'num_envs':args.num_envs,
            'seed':args.seed,'all_sensors_and_diagnostics':True,'optimizer_epochs':5,'minibatches':8,
            'rollout_steps':24,'started_unix':time.time()}
    write(args.output_dir/'result.json',record)
    env=None
    try:
        if args.mode=='precision':
            from src.mujoco_warp_runtime import configure_runtime,write_runtime_provenance
            from scripts.run_lp_acrl_cycle import validate_runtime_provenance
            configure_runtime()
            from mjlab.utils.torch import configure_torch_backends
            from src.benchmarks.blind_loco.policy import load_policy
            from src.experiment_control.precision_contract import check_fixed_input
            configure_torch_backends()
            runtime=write_runtime_provenance(args.output_dir/'runtime.json',role='observer_precision_contract')
            validate_runtime_provenance(runtime)
            actor,h,_=load_policy(args.checkpoint,'cuda:0')
            generator=torch.Generator(device='cpu').manual_seed(99173)
            normal=actor.source_encoder.obs_normalizer
            flat=(torch.randn(args.num_envs,h*47,generator=generator)*(normal.std.cpu()+normal.eps)+normal.mean.cpu())
            history=flat.reshape(args.num_envs,h,47).to('cuda:0')
            with torch.inference_mode():actual=actor(TensorDict({'actor':history},batch_size=[args.num_envs]))
            result,tensors=check_fixed_input(actor,history[:96],actual[:96])
            record.update(result)
            # This is a numerical falsification fixture, not a physics rollout.
            if result['actual_production_vs_cpu_fp32_max_abs']<=2e-5:
                raise RuntimeError('Fixture did not reproduce the mixed-precision false assertion')
            np.savez_compressed(args.output_dir/'fixed_input_precision.npz',**{k:v.numpy() for k,v in tensors.items()})
            record.update(status='passed',mixed_precision_red_assertion_reproduced=True,
                          same_precision_original_strict_tolerance_passed=True,finished_unix=time.time())
            write(args.output_dir/'result.json',record);print(json.dumps(record,indent=2),flush=True)
            return
        import faulthandler
        faulthandler.dump_traceback_later(120,repeat=True)
        try:env,wrapped,runner,inputs=create_runner(args.num_envs,args.output_dir,seed=args.seed)
        finally:faulthandler.cancel_dump_traceback_later()
        record['actor_input_contract']=inputs
        record['terminate_body_ground_contact']=env.cfg.terminate_body_ground_contact
        if args.mode=='probe':
            if args.checkpoint is None:raise ValueError('probe needs the actual controller checkpoint')
            checkpoint=torch.load(args.checkpoint,map_location='cuda:0',weights_only=False)
            actor=runner.alg.get_policy()
            actor.load_state_dict(checkpoint['actor_state_dict'],strict=True)
            runner.alg.eval_mode()
            original={n:t.detach().clone() for n,t in actor.state_dict().items()}
            numeric_checks=[]
            record['checkpoint_sha256']=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
            env.reset(seed=args.seed);obs=wrapped.get_observations()
            sample=torch.linspace(0,args.num_envs-1,min(args.num_envs,96),device='cuda:0').long()
            arrays={k:[] for k in ('history','source_normalized','actor_normalized','velocity_estimated','velocity_true',
                                  'latent','policy_input','action','previous_action','ctrl_before','ctrl_after','done')}
            sum_abs=torch.zeros(3,device='cuda:0');sum_bias=torch.zeros(3,device='cuda:0')
            n=ended=0;previous_action_error=0.
            with torch.inference_mode():
                for step in range(args.probe_steps):
                    history=obs[actor.source_obs_group]
                    encoded=actor.source_encoder.obs_normalizer(history.flatten(1))
                    current=actor.obs_normalizer(history[:,-1])
                    vhat,latent=actor.source_encoder.policy_features(history)
                    features=torch.cat((current,vhat,latent),-1)
                    recomputed=actor.distribution.deterministic_output(actor.mlp(features))
                    actions=actor(obs)
                    torch.testing.assert_close(actions,recomputed,rtol=0,atol=0)
                    prior=env.action_manager.action
                    previous_action_error=max(previous_action_error,float((history[:,-1,-12:]-prior).abs().max()))
                    if previous_action_error!=0.:raise RuntimeError('History latest action disagrees with actual previous action')
                    if step in (0,args.probe_steps-1):
                        from src.experiment_control.precision_contract import check_fixed_input
                        check,tensors=check_fixed_input(actor,history[sample],actions[sample])
                        np.savez_compressed(args.output_dir/f'fixed_input_step{step}.npz',**{k:v.numpy() for k,v in tensors.items()})
                        numeric_checks.append(check)
                    truth=obs['velocity'].reshape(args.num_envs,3)
                    error=vhat-truth;sum_abs+=error.abs().sum(0);sum_bias+=error.sum(0);n+=args.num_envs
                    data={'history':history,'source_normalized':encoded,'actor_normalized':current,
                          'velocity_estimated':vhat,'velocity_true':truth,'latent':latent,'policy_input':features,
                          'action':actions,'previous_action':prior,'ctrl_before':env.sim.data.ctrl}
                    for name,value in data.items():arrays[name].append(value[sample].detach().cpu().numpy().copy())
                    obs,reward,done,extras=wrapped.step(actions)
                    check_nan(obs,reward,done)
                    arrays['ctrl_after'].append(env.sim.data.ctrl[sample].detach().cpu().numpy().copy())
                    arrays['done'].append(done[sample].cpu().numpy().copy());ended+=int(done.sum())
                    if (step+1)%48==0:print(f'[PROBE] {step+1}/{args.probe_steps}',flush=True)
            for name,value in actor.state_dict().items():
                torch.testing.assert_close(value,original[name],rtol=0,atol=0)
            arrays={k:np.stack(v) for k,v in arrays.items()}
            arrays['env_ids']=sample.cpu().numpy()
            np.savez_compressed(args.output_dir/'real_policy_trace.npz',**arrays)
            torch.save({k:v.cpu() for k,v in actor.state_dict().items()},args.output_dir/'actor_state_for_recompute.pt')
            record.update(status='passed',velocity_estimation_mae=(sum_abs/n).cpu().tolist(),
                velocity_estimation_bias=(sum_bias/n).cpu().tolist(),counted_states=n,all_episode_ends=ended,
                numerical_contract_checks=numeric_checks,previous_action_history_max_error=previous_action_error,
                policy_parameters_and_normalizers_unchanged=True,
                scope='Observed real training-distribution trajectories; not a counterfactual or the frozen tracking benchmark')
        else:
            runner.alg.train_mode();runner.logger.writer=MemoryWriter()
            env.reset(seed=args.seed);obs=wrapped.get_observations()
            results=[];ended=0
            torch.cuda.reset_peak_memory_stats()
            for index in range(args.warmup_updates+args.measure_updates):
                torch.cuda.synchronize();begin=time.perf_counter()
                with torch.inference_mode():
                    for _ in range(24):
                        actions=runner.alg.act(obs)
                        obs,reward,done,extras=wrapped.step(actions)
                        check_nan(obs,reward,done)
                        runner.alg.process_env_step(obs,reward,done,extras)
                        runner.logger.process_env_step(reward,done,extras,None)
                        ended+=int(done.sum())
                    torch.cuda.synchronize();collected=time.perf_counter()
                    runner.alg.compute_returns(obs)
                losses=runner.alg.update()
                runner.logger.ep_extras.clear()
                torch.cuda.synchronize();end=time.perf_counter()
                if any(not math.isfinite(float(v)) for v in losses.values()):
                    raise RuntimeError('Nonfinite update output')
                item={'collection_seconds':collected-begin,'learning_seconds':end-collected,'total_seconds':end-begin,
                      'losses':{k:float(v) for k,v in losses.items()}}
                if index>=args.warmup_updates:results.append(item)
                print(f'[TRAIN_CAPACITY] {index+1} collection={collected-begin:.4f}s learning={end-collected:.4f}s',flush=True)
            seconds=statistics.median(r['total_seconds'] for r in results)
            record.update(status='passed',updates=results,median_update_seconds=seconds,
                median_collection_seconds=statistics.median(r['collection_seconds'] for r in results),
                median_learning_seconds=statistics.median(r['learning_seconds'] for r in results),
                environment_steps_per_second=args.num_envs*24/seconds,
                measured_sample_count=args.num_envs*24*len(results),all_episode_ends=ended,
                completed_learning_iterations=runner.alg.completed_learning_iterations,
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                cuda_free_total_bytes=list(torch.cuda.mem_get_info()),
                scope='Complete PPO/HIM update throughput, not evidence of learning benefit from increasing rollout batch')
        record['finished_unix']=time.time();write(args.output_dir/'result.json',record)
        print(json.dumps(record,indent=2),flush=True)
    except BaseException as error:
        record.update(status='failed',error=repr(error),finished_unix=time.time());write(args.output_dir/'result.json',record)
        raise
    finally:
        if env is not None:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('capacity','probe','precision'),required=True)
    p.add_argument('--num-envs',type=int,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--probe-steps',type=int,default=240)
    p.add_argument('--warmup-updates',type=int,default=2)
    p.add_argument('--measure-updates',type=int,default=5)
    args=p.parse_args()
    if args.num_envs<1 or args.measure_updates<1:raise ValueError('Positive counts required')
    run(args)

if __name__=='__main__':main()
