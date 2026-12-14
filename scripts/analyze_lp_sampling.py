"""在 CPU 上量化 LP 采样温度的影响，不改权重/课程状态，不运行仿真。

输入是训练 checkpoint（只读取 infos['lp_acrl']）或只读采集器的 snapshot.json。
示例：python -m scripts.analyze_lp_sampling --input model_10700.pt \
  --temperatures .2 .1 .05 .02 --output-dir artifacts/lp_sampling_analysis
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from src.tasks.velocity.mdp.lp_acrl import MIN_WINDOWS_FOR_PROGRESS


def read_states(path: Path):
  """Read the two explicit input formats; never modify the input checkpoint."""
  if path.suffix == '.json':
    payload = json.loads(path.read_text())
    return [(item['iter'], item['lp_acrl']) for item in payload['checkpoints']]
  if path.suffix == '.pt':
    payload = torch.load(path, map_location='cpu', weights_only=True)
    return [(payload['iter'], payload['infos']['lp_acrl'])]
  raise ValueError('Input must be a training .pt or a collected snapshot .json')


def analyze_states(states, temperatures):
  """Fixed-state sensitivity, NOT a counterfactual estimate of learning gains."""
  if not temperatures or any(not math.isfinite(t) or t <= 0 for t in temperatures):
    raise ValueError('Temperatures must be finite and positive')
  rows, stability = [], []
  previous_top, previous_iter = None, None
  for iteration, state in sorted(states, key=lambda item: item[0]):
    progress = torch.as_tensor(state['progress'], dtype=torch.float64, device='cpu')
    windows = torch.as_tensor(state['windows'], device='cpu')
    observed_p = torch.as_tensor(state['probabilities'], dtype=torch.float64, device='cpu')
    cfg = state['contract']['cfg']
    n = len(progress)
    if (progress.ndim != 1 or not n or windows.shape != progress.shape
        or observed_p.shape != progress.shape or not torch.isfinite(progress).all()
        or not torch.isfinite(observed_p).all() or (observed_p < 0).any()
        or not torch.isclose(observed_p.sum(), torch.tensor(1., dtype=torch.float64), atol=1e-14, rtol=0)):
      raise ValueError(f'Invalid LP statistics at iteration {iteration}')
    if state['contract']['version'] not in (3, 4) or cfg['sampling'] not in ('adaptive', 'uniform'):
      raise ValueError('Analysis requires a full-catalogue v3 or v4 sampler')
    ready = bool((windows >= MIN_WINDOWS_FOR_PROGRESS).all())
    active = cfg['sampling'] == 'adaptive' and ready
    expected_p = (torch.softmax(progress / cfg['temperature'], 0) if active
                  else torch.full_like(progress, 1 / n))
    if not torch.allclose(expected_p, observed_p, atol=1e-14, rtol=0):
      raise ValueError(f'Recorded probabilities do not match progress/config at iteration {iteration}')
    top_count = math.ceil(.1 * n)
    top = set(progress.topk(top_count).indices.tolist())
    # Ranking overlap is meaningful only after progress estimates exist.
    if active:
      if previous_top is not None:
        stability.append({'previous_iteration': previous_iter, 'iteration': iteration,
                          'top_task_count': top_count,
                          'retained_top_task_fraction': len(top & previous_top) / top_count})
      previous_top, previous_iter = top, iteration
    for temperature in temperatures:
      p = (torch.softmax(progress / temperature, 0) if active
           else torch.full_like(progress, 1 / n))
      entropy = float(torch.special.entr(p).sum())
      effective = math.exp(entropy)
      rows.append({'iteration': iteration, 'temperature': temperature, 'tasks': n,
                   'ready': ready, 'sampling': cfg['sampling'],
                   'progress_std': float(progress.std(unbiased=False)),
                   'entropy': entropy, 'effective_tasks': effective,
                   'effective_task_fraction': effective / n,
                   'top_10_percent_task_count': top_count,
                   'top_10_percent_mass': float(p.topk(top_count).values.sum()),
                   'probability_min': float(p.min()), 'probability_max': float(p.max())})
  if not rows:
    raise ValueError('No curriculum checkpoints found')
  return rows, stability


def write_analysis(output: Path, rows, stability, *, source: Path):
  output.mkdir(parents=True, exist_ok=False)
  metadata = {'source': str(source.resolve()), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'semantics': 'CPU fixed-progress sensitivity; no training, no checkpoint mutation',
              'rows': rows, 'top_task_stability': stability}
  (output / 'sampling.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
  with (output / 'sampling.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  lines = ['# LP 采样温度：固定课程状态的离线敏感性分析', '',
           '有效任务数 = exp(采样熵)，等概率时等于任务总数；越小表示采样越集中。',
           '这里只更换 softmax 温度，不更换进展定义。结果不证明学习收益，也不代表调整温度后训练会沿同一轨迹发展。', '',
           '| iteration | 温度 | 进展标准差 | 有效任务数 | 前10%任务概率质量 | 最大单任务概率 |',
           '|---:|---:|---:|---:|---:|---:|']
  for row in rows:
    lines.append(f"| {row['iteration']} | {row['temperature']:g} | {row['progress_std']:.5f} | "
                 f"{row['effective_tasks']:.2f}/{row['tasks']} | {row['top_10_percent_mass']:.2%} | "
                 f"{row['probability_max']:.2%} |")
  lines += ['', '## 高进展任务排名的持续性', '',
            '按进展排序的前10%任务集合，与相邻存档的重叠比例如下。低重叠不等于已证明噪声，也可能是真实阶段变化；但不能假定当前高进展任务长期有效。', '',
            '| 前一存档 | 当前存档 | 高进展任务保留比例 |', '|---:|---:|---:|']
  for row in stability:
    lines.append(f"| {row['previous_iteration']} | {row['iteration']} | {row['retained_top_task_fraction']:.2%} |")
  lines += ['', '冷启动和 uniform 对照始终使用全任务均匀分布，温度不改变这两种行为。',
            '降低温度会同时放大真实进展和窗口波动；不能仅凭“更集中”就判定课程更好。',
            '正式修改温度会改变课程 checkpoint 契约，不应混用旧课程统计继续训练。']
  (output / 'report.md').write_text('\n'.join(lines) + '\n')


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--input', type=Path, required=True)
  parser.add_argument('--temperatures', type=float, nargs='+', default=[.2, .1, .05, .02])
  parser.add_argument('--output-dir', type=Path, required=True)
  args = parser.parse_args()
  rows, stability = analyze_states(read_states(args.input), args.temperatures)
  write_analysis(args.output_dir, rows, stability, source=args.input)
  print(args.output_dir / 'report.md')


if __name__ == '__main__':
  main()
