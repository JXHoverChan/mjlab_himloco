"""Read-only TensorBoard views of the LP sampler's next-episode probabilities."""
from __future__ import annotations

import torch

from src.tasks.velocity.mdp.lp_acrl import COMMAND_TASKS, LearningProgressSampler


def task_probability_tables(sampler: LearningProgressSampler):
  """Return exact joint probabilities and terrain/command marginals on CPU.

  Flat has one logical level, not a padded row for every terrain level. Marginal
  probabilities are sums, not means, so each displayed table has total mass one.
  """
  rows = tuple(dict.fromkeys((task.terrain, task.level) for task in sampler.tasks))
  terrains = tuple(dict.fromkeys(task.terrain for task in sampler.tasks))
  row_index = {key: index for index, key in enumerate(rows)}
  terrain_index = {name: index for index, name in enumerate(terrains)}
  probabilities = sampler.probabilities.detach().cpu()
  joint = probabilities.new_zeros((len(rows), len(sampler.command_tasks)))
  marginal = probabilities.new_zeros((len(terrains), len(sampler.command_tasks)))
  for task, probability in zip(sampler.tasks, probabilities, strict=True):
    joint[row_index[task.terrain, task.level], task.command_index] = probability
    marginal[terrain_index[task.terrain], task.command_index] += probability
  return joint, [f'{terrain} / L{level}' for terrain, level in rows], marginal, list(terrains)


def _probability_figure(values, row_labels, *, title, command_tasks=COMMAND_TASKS):
  # Import rendering only for actual TensorBoard snapshots, not every env step.
  from matplotlib.backends.backend_agg import FigureCanvasAgg
  from matplotlib.figure import Figure
  from matplotlib.ticker import PercentFormatter

  figure = Figure(figsize=(14, max(5., .22 * len(row_labels) + 3.)), dpi=100)
  FigureCanvasAgg(figure)
  axes = figure.subplots()
  image = axes.imshow(values.numpy(), aspect='auto', interpolation='nearest',
                      cmap='viridis', vmin=0., vmax=float(values.max()))
  axes.set_yticks(range(len(row_labels)), row_labels, fontsize=7)
  commands = ['standing' if name == 'standing' else f'{name} {lo:g}:{hi:g}'
              for name, lo, hi in command_tasks]
  axes.set_xticks(range(len(commands)), commands, rotation=40, ha='right', fontsize=8)
  axes.set_xlabel('Command task (planar/combined ranges are normalized shell radii)')
  axes.set_ylabel('Terrain / difficulty level' if len(row_labels) > 7 else 'Terrain')
  axes.set_title(title + '\nNext-episode sampling probability; not live environment occupancy', fontsize=10)
  colorbar = figure.colorbar(image, ax=axes, pad=.02)
  colorbar.formatter = PercentFormatter(xmax=1., decimals=2)
  colorbar.update_ticks()
  colorbar.set_label('Probability (linear; scale shown for this snapshot)')
  figure.tight_layout()
  return figure


def write_lp_probability_heatmaps(writer, sampler: LearningProgressSampler, *, iteration: int):
  """Write at checkpoint cadence; never mutate the sampler, RNG, or config."""
  joint, rows, marginal, terrains = task_probability_tables(sampler)
  state = (f'iteration={iteration}, temperature={sampler.cfg.temperature:g}, '
           f'profile={sampler.cfg.command_profile}, ready={sampler.ready}')
  for tag, values, labels, title in (
      ('LP-ACRL/joint_task_probability', joint, rows, 'Joint task probability'),
      ('LP-ACRL/terrain_command_probability', marginal, terrains, 'Terrain-command marginal probability')):
    figure = _probability_figure(values, labels, title=f'{title} | {state}', command_tasks=sampler.command_tasks)
    writer.add_figure(tag, figure, global_step=iteration, close=True)
