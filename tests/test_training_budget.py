"""A saved iteration label is not a count of successful rollout updates."""
from types import SimpleNamespace

import pytest

from src.training_budget import configure_iteration_budget


def runner(completed=None, step=68040):
  state = {'state': {0: {'step': step}, 1: {'step': step}}, 'param_groups': []}
  return SimpleNamespace(current_learning_iteration=3400, alg=SimpleNamespace(
    completed_learning_iterations=completed,
    num_learning_epochs=5, num_mini_batches=4,
    ppo_optimizer=SimpleNamespace(state_dict=lambda: state)))


def test_legacy_resume_accounts_for_duplicated_labels_without_exceeding_budget():
  obj = runner()
  plan = configure_iteration_budget(obj, total=10001, legacy_completed=3402, additional=10001)
  assert plan.completed == 3402
  assert plan.additional == 6599
  assert plan.start_iteration == obj.current_learning_iteration == 3402
  assert plan.final_iteration == 10000
  assert obj.alg.completed_learning_iterations == 3402


def test_legacy_count_requires_explicit_audited_migration():
  with pytest.raises(ValueError, match='legacy'):
    configure_iteration_budget(runner(), total=10001, legacy_completed=None, additional=10001)


def test_legacy_migration_checks_optimizer_evidence():
  obj = runner()
  with pytest.raises(ValueError, match='optimizer'):
    configure_iteration_budget(obj, total=10001, legacy_completed=3401, additional=10001)
  assert obj.alg.completed_learning_iterations is None
  assert obj.current_learning_iteration == 3400


def test_new_checkpoint_resumes_at_next_unambiguous_index():
  obj = runner(completed=5401, step=108020)
  obj.current_learning_iteration = 5400
  plan = configure_iteration_budget(obj, total=7401, legacy_completed=None, additional=20001)
  assert plan.additional == 2000
  assert obj.current_learning_iteration == 5401
  assert plan.final_iteration == 7400


def test_default_additional_iteration_semantics_unchanged():
  obj = runner()
  plan = configure_iteration_budget(obj, total=None, legacy_completed=None, additional=601)
  assert obj.current_learning_iteration == 3400
  assert plan.additional == 601
  assert plan.final_iteration == 4000
  assert obj.alg.completed_learning_iterations is None


@pytest.mark.parametrize('total,completed', [(3402,3402),(3401,3402),(0,0),(-1,0),(1.5,0),(True,0)])
def test_invalid_or_exhausted_budget_is_rejected(total, completed):
  with pytest.raises(ValueError):
    configure_iteration_budget(runner(completed=completed), total=total,
                                legacy_completed=None, additional=1)


def test_legacy_override_cannot_replace_a_known_counter():
  with pytest.raises(ValueError, match='already'):
    configure_iteration_budget(runner(completed=3402), total=10001,
                                legacy_completed=3402, additional=1)
