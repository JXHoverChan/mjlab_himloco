"""Removing a candidate cap must not reset history or weaken other gates."""
import pytest

from src.experiment_control.server_runtime import candidate_capacity_available


@pytest.mark.parametrize('limit,count,additional,expected', [
    (8, 7, 1, True), (8, 8, 1, False), (8, 8, 0, True), (8, 9, 0, False),
    (None, 8, 1, True), (None, 1000, 1, True), (None, 1000, 0, True),
])
def test_explicit_unbounded_or_positive_finite_cap(limit, count, additional, expected):
    assert candidate_capacity_available(count, limit, additional=additional) is expected


@pytest.mark.parametrize('limit', [False, True, 0, -1, 8.0, 'unlimited', float('inf')])
def test_invalid_limits_are_not_implicit_authorization(limit):
    with pytest.raises(ValueError, match='candidate limit'):
        candidate_capacity_available(8, limit)


@pytest.mark.parametrize('count,additional', [(True, 1), (-1, 1), (8.0, 1), (8, True), (8, -1)])
def test_invalid_counts_are_rejected(count, additional):
    with pytest.raises(ValueError, match='candidate count'):
        candidate_capacity_available(count, None, additional=additional)


def test_actual_ablation_admission_supports_more_than_eight_candidates():
    from src.experiment_control.him_sampling_ablation import validate_ablation_bounds
    validate_ablation_bounds(start=16001, target=18001, max_wall_hours=9,
                             remaining_gpu_hours=20, candidate_count=8, candidate_cap=None)


@pytest.mark.parametrize('script', ['probe_him_native_step_repeat.py',
                                  'probe_him_native_solve_boundary.py',
                                  'run_him_tracking_repeatability.py'])
def test_external_controller_direct_entry_keeps_lazy_bootstrap(script):
    import os
    from pathlib import Path
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    env.pop('PYTHONPATH', None)
    result = subprocess.run([sys.executable, str(root/'scripts'/script), '--help'],
                            cwd=root, env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout
