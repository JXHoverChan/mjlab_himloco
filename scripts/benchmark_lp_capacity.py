"""Bounded server-only throughput sweep after the paired geometry gate.

No training, optimizer steps or checkpoint writes. Each configuration runs in a
fresh process. A failed/OOM/numerically-invalid case stops the sweep; nothing is
silently disabled, retried with lower fidelity, or resumed from a broken state.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_gate(path, patch_size, *, terminate_body_ground_contact=False, reward_profile=None):
    result = json.loads(path.read_text())
    if (result.get('status') != 'passed' or result.get('patch_size_m') != patch_size
            or result.get('levels') != 10 or not result.get('authored_geometry_and_assets_match')
            or not result.get('disk_assets_reloaded') or not result.get('heightfield_asset_cache')
            or not result.get('contact_pairs_verified') or not result.get('partial_reset_preserves_other_worlds')
            or result.get('steps', 0) < 32
            or set(result.get('positions', ())) != {'center','interior','x_minus','x_plus','y_minus','y_plus'}):
        raise ValueError('Requires the same-patch, 10-level, 32-step, six-position paired correctness gate')
    if result.get('terminate_body_ground_contact', False) is not terminate_body_ground_contact:
        raise ValueError('Geometry proof uses a different body-ground failure contract')
    if terminate_body_ground_contact and not {
        'src/tasks/velocity/config/go2/env_cfgs.py', 'src/tasks/velocity/mdp/terminations.py',
        'scripts/check_terrain_bank.py',
    } <= result['source_sha256'].keys():
        raise ValueError('Fresh body-ground geometry proof lacks source fingerprints')
    if reward_profile is not None:
        required_rays = {'terrain_scan', 'foot_height_scan'}
        if reward_profile == 'paper_aligned':
            required_rays.add('him_base_height_scan')
        if (result.get('reward_profile') != reward_profile
            or not required_rays <= set(result.get('compared_raycast_sensors', ()))
            or not required_rays <= result.get('max_errors', {}).keys()):
            raise ValueError('Geometry proof must include the actual reward profile and all required raycasts')
    for name, expected in result['source_sha256'].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f'Source changed since correctness verification: {name}')
    return result


def plan_cases(counts, atlas_envs):
    if not counts or any(n < 1 for n in counts) or len(set(counts)) != len(counts) or atlas_envs < 1:
        raise ValueError('Environment counts must be positive and unique')
    return [('atlas',atlas_envs), *[('bank',n) for n in counts]]


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)


def publish(output, state):
    write_json(output/'state.json', state)
    lines=['# 服务器 LP-ACRL 地形表示与环境批量吞吐', '',
           '128m（或命令指定尺寸），完整扫描、NaN guard 200帧及详细数值诊断；无优化器更新、无checkpoint写入。',
           '显存为每500 ms的nvidia-smi监测值，包含Warp和初始化；不是连续瞬时峰值，可能漏过短时分配。',
           '不同环境数量不是相同样本预算；此表只选择采样批量，不证明学习效率或训练收益。', '',
           '| 表示 | 环境数 | 24步采样中位数 (s) | 环境步/s | 显存监测峰值 (MiB) | 相对完整旧地图吞吐 |',
           '|---|---:|---:|---:|---:|---:|']
    baseline=next((c['result']['env_steps_per_second'] for c in state['cases']
                   if c['representation']=='atlas' and c.get('result',{}).get('status')=='complete'),None)
    for case in state['cases']:
        r=case.get('result',{})
        if r.get('status') == 'complete':
            rate=r['env_steps_per_second']
            relative=f"{rate/baseline:.2f}x" if baseline else "待对照"
            lines.append(f"| {case['representation']} | {case['num_envs']} | {r['median_rollout_seconds']:.4f} | {rate:.0f} | {case.get('gpu_peak_mib','')} | {relative} |")
        else:
            lines.append(f"| {case['representation']} | {case['num_envs']} | {case['status']} | | | |")
    lines += ['', f"状态：{state['status']}。详情及每组命令见 state.json 和各组 collection.log。"]
    (output/'report.md').write_text('\n'.join(lines)+'\n')


def run(args):
    gate=validate_gate(args.validation_result, args.patch_size)
    cases=plan_cases(args.env_counts,args.atlas_envs)
    if args.bank_first:
        cases.insert(0,cases.pop(1))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    state={'status':'running', 'started_utc':datetime.now(timezone.utc).isoformat(),
           'argv':sys.argv, 'validation_result':str(args.validation_result.resolve()),
           'validation_sha256':sha(args.validation_result), 'actor_checkpoint':str(args.actor_checkpoint),
           'actor_sha256':sha(args.actor_checkpoint), 'gpu_sampling_interval_ms':500,
           'gpu_peak_scope':'sampled nvidia-smi process lifetime including initialization; not a continuous instantaneous maximum', 'cases':[]}
    publish(args.output_dir,state)
    for representation,count in cases:
        # Fail if the GPU is being used by another job. Do not stop that job.
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                         '--format=csv,noheader,nounits'],text=True).strip()
        if active:
            state['status']='stopped_gpu_in_use'
            state['foreign_gpu_pids']=active
            publish(args.output_dir,state)
            raise RuntimeError(f'Server GPU is already in use: {active}')
        validate_gate(args.validation_result,args.patch_size)
        output=args.output_dir/f'{representation}_{count}'
        output.mkdir()
        command=[sys.executable,'-u','-m','scripts.benchmark_lp_collection','--worker',
                 '--terrain-representation',representation,'--num-envs',str(count),
                 '--patch-sizes',str(args.patch_size),'--sensor-modes','all',
                 '--episode-length-s','20','--steps-per-rollout','24',
                 '--warmup-rollouts',str(args.warmup_rollouts),
                 '--measure-rollouts',str(args.measure_rollouts),'--breakdown-steps','4',
                 '--init-stack-after-s','120',
                 '--actor-checkpoint',str(args.actor_checkpoint),'--seed','42',
                 '--output-dir',str(output)]
        if representation=='bank':
            command += ['--heightfield-asset-cache',gate['heightfield_asset_cache']]
        case={'representation':representation,'num_envs':count,'status':'running','argv':command}
        state['cases'].append(case)
        publish(args.output_dir,state)
        print(f'[CAPACITY] START {representation}/{count}',flush=True)
        with (output/'gpu.csv').open('w') as gpu, (output/'collection.log').open('w') as log:
            monitor=subprocess.Popen(['nvidia-smi','--id=0',
                '--query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw',
                '--format=csv,noheader,nounits','--loop-ms=500'],stdout=gpu,stderr=subprocess.STDOUT)
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            try:
                code=child.wait(timeout=args.max_case_seconds)
            except BaseException as exc:
                child.send_signal(signal.SIGINT)
                try: child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
                case['status']='interrupted'
                case['error']=f'{type(exc).__name__}: {exc}'
                state['status']='stopped'
                publish(args.output_dir,state)
                raise
            finally:
                monitor.terminate();monitor.wait()
        rows=list(csv.reader((output/'gpu.csv').read_text().splitlines()))
        memory=[float(row[2]) for row in rows if len(row)==5]
        case['gpu_peak_mib']=max(memory) if memory else None
        case['exit_code']=code
        path=output/'result.json'
        if path.exists(): case['result']=json.loads(path.read_text())
        window=case.get('result',{}).get('measurement_window_unix_s')
        if window:
            measured=[row for row in rows if len(row)==5 and
                window[0] <= datetime.strptime(row[0].strip(),'%Y/%m/%d %H:%M:%S.%f').timestamp() <= window[1]]
            if measured:
                case['gpu_measured_median_utilization_percent']=statistics.median(float(row[1]) for row in measured)
                case['gpu_measured_peak_mib']=max(float(row[2]) for row in measured)
        complete=code == 0 and case.get('result',{}).get('status') == 'complete'
        case['status']='complete' if complete else 'failed'
        if not complete:
            state['status']='failed'
            publish(args.output_dir,state)
            raise RuntimeError(f'Case failed: {output}/collection.log; sweep stopped without retries')
        publish(args.output_dir,state)
        print(f"[CAPACITY] DONE {representation}/{count}: {case['result']['env_steps_per_second']:.0f} env-step/s; peak={case['gpu_peak_mib']} MiB",flush=True)
    state['status']='complete'
    state['finished_utc']=datetime.now(timezone.utc).isoformat()
    publish(args.output_dir,state)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation-result',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--actor-checkpoint',type=Path,required=True)
    p.add_argument('--patch-size',type=float,default=128.)
    p.add_argument('--env-counts',type=int,nargs='+',default=[6144,12288,24576])
    p.add_argument('--bank-first',action='store_true',help='先出新表示的采样结果，再运行完整旧地图对照')
    p.add_argument('--atlas-envs',type=int,default=6144)
    p.add_argument('--warmup-rollouts',type=int,default=3)
    p.add_argument('--measure-rollouts',type=int,default=5)
    p.add_argument('--max-case-seconds',type=int,default=1800)
    args=p.parse_args()
    for name in ('warmup_rollouts','measure_rollouts','max_case_seconds'):
        if getattr(args,name)<1:p.error(f'{name} must be positive')
    args.actor_checkpoint=args.actor_checkpoint.resolve(strict=True)
    args.validation_result=args.validation_result.resolve(strict=True)
    args.output_dir=args.output_dir.resolve()
    run(args)


if __name__=='__main__':
    main()
