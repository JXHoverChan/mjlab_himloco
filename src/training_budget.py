"""Explicit total-update budgets; keep the upstream additional-iteration API intact."""
from dataclasses import dataclass


def _count(value, name):
  if isinstance(value, bool) or not isinstance(value, int) or value < 0:
    raise ValueError(f'{name} must be a nonnegative integer')
  return value


@dataclass(frozen=True)
class IterationPlan:
  completed: int | None
  additional: int
  start_iteration: int
  final_iteration: int
  total: int | None


def configure_iteration_budget(runner, *, total, legacy_completed, additional):
  """Use a successful-update counter, not a saved zero-based iteration label.

  Old checkpoints need an explicit audited migration count. For HIM's fixed
  full minibatch loop, all PPO Adam steps must corroborate that count. This is
  validation of supplied evidence, not an automatic guess from a filename.
  """
  if total is None:
    if legacy_completed is not None:
      raise ValueError('legacy_completed requires an explicit total budget')
    start = runner.current_learning_iteration
    return IterationPlan(None, additional, start, start + additional - 1, None)
  _count(total, 'total')
  if not hasattr(runner.alg, 'completed_learning_iterations'):
    raise ValueError('A total budget requires an algorithm with a successful-update counter')
  completed = runner.alg.completed_learning_iterations
  if completed is None:
    if legacy_completed is None:
      raise ValueError('A legacy checkpoint requires an explicit audited legacy_completed count')
    completed = _count(legacy_completed, 'legacy_completed')
    state = runner.alg.ppo_optimizer.state_dict()['state']
    expected = completed * runner.alg.num_learning_epochs * runner.alg.num_mini_batches
    if not state or any('step' not in s or float(s['step']) != expected for s in state.values()):
      raise ValueError('Legacy count does not match all PPO optimizer step counters')
  elif legacy_completed is not None:
    raise ValueError('The checkpoint already has a completed-update counter; do not override it')
  _count(completed, 'completed')
  if total <= completed:
    raise ValueError(f'Total budget {total} is already reached by {completed} completed updates')
  # Commit only after all checks, and opt in to canonical labels explicitly.
  runner.alg.completed_learning_iterations = completed
  runner.current_learning_iteration = completed
  return IterationPlan(completed, total - completed, completed, total - 1, total)
