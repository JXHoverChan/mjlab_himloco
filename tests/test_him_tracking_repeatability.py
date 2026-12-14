"""CPU-only tests for pairing/archival checks in the unchanged-replay gate."""
from copy import deepcopy

import pytest

from scripts.run_him_tracking_repeatability import compare_condition, replace_output
from scripts.calibrate_him_tracking_replay import repeatability


def trials():
    return [dict(condition='slopes_combined_r2', repeat=0, test=i, level=i % 4 + 1,
                 terrain='slope', initial_sha=f'initial-{i}', command_sha=f'cmd-{i}',
                 cmd_vx=1., cmd_vy=0.25, cmd_yaw=0.5, linear_error=0.2, angular_error=0.1,
                 survival=int(i >= 8), failure='patch_exit' if i < 8 else '')
            for i in range(512)]


def test_repeatability_uses_paired_labels_not_net_count():
    old = trials()
    new = deepcopy(old)
    for i in (0, 1, 2, 8, 9, 10):
        new[i]['survival'] ^= 1
        new[i]['failure'] = '' if new[i]['survival'] else 'patch_exit'
    paired = compare_condition(old, new)
    assert paired['reference']['survived'] == paired['native']['survived']
    assert paired['native_reference_failed_trial_id_changes'] == 6
    assert not repeatability([paired])
    new[10] = old[10]
    assert repeatability([compare_condition(old, new)])


@pytest.mark.parametrize('metric', ['linear_error', 'angular_error'])
def test_every_error_must_pass_independently(metric):
    old = trials()
    new = [{**r, metric: r[metric] * 1.011} for r in old]
    assert not repeatability([compare_condition(old, new)])
    assert repeatability([compare_condition(old, old)])


@pytest.mark.parametrize('field', ['initial_sha', 'terrain', 'cmd_vx'])
def test_pairing_rejects_changed_initial_state_terrain_or_command(field):
    old = trials()
    new = deepcopy(old)
    new[0][field] = 'different'
    with pytest.raises(ValueError, match='identity'):
        compare_condition(old, new)


def test_no_filtering_of_raw_trials_or_numerical_faults():
    old = trials()
    with pytest.raises(ValueError, match='identity'):
        compare_condition(old, old[1:])
    new = deepcopy(old)
    new[0]['failure'] = 'patch_exit,numerical'
    with pytest.raises(FloatingPointError):
        compare_condition(old, new)
    new[0] = {**old[0], 'linear_error': float('nan')}
    with pytest.raises(ValueError, match='finite'):
        compare_condition(old, new)


def test_exact_one_output_change():
    argv = ['python', '--device', 'cuda:0', '--output-dir', '/old', '--label', '/old']
    assert replace_output(argv, '/old', '/new') == [*argv[:4], '/new', *argv[5:]]
    assert argv[4] == '/old'
    with pytest.raises(ValueError):
        replace_output(argv + ['--output-dir', '/else'], '/old', '/new')
    with pytest.raises(ValueError):
        replace_output(argv, '/other', '/new')
