"""Fast CPU checks of the mirror campaign's measurement and decision boundaries."""
import pytest

from scripts.probe_him_mirror_capacity import (
    ARMS, ENVS, PATH_FLAGS, PROBE_UPDATES, START, STEPS, commands_for, parse_capacity, recipe_args,
)
from scripts.run_him_mirror_pair import ROUTES, assess_screen, terrain


def test_pair_flags_freeze_every_nested_setting_except_mirror(tmp_path):
    commands = commands_for(tmp_path, tmp_path/'run', tmp_path/'parent.pt', START+1000, tag='paired')
    excluded = PATH_FLAGS | {'--agent.algorithm.actor-mirror-loss-coef'}
    assert recipe_args(commands['mirror'], exclude=excluded) == recipe_args(commands['control'], exclude=excluded)
    for arm, command in commands.items():
        config = recipe_args(command, exclude=set())[1]
        assert config['--env.scene.num-envs'] == str(ENVS)
        assert config['--agent.num-steps-per-env'] == str(STEPS)
        assert config['--enable-nan-guard'] == 'True'
        assert float(config['--agent.algorithm.actor-mirror-loss-coef']) == ARMS[arm]
        assert config['--checkpoint-file'] == str(tmp_path/'parent.pt')


def test_capacity_rejects_partial_updates_and_retains_startup_time(tmp_path):
    log, samples = (tmp_path/f for f in ('train.log','gpu.csv'))
    per_iteration = 'Collection time: 5.200s\nLearning time: 0.800s\nMean actor_mirror loss: 0.0123\nIteration time: 6.00s\n'
    samples.write_text('2026/11/15 14:00:00.0, 92, 80000, 81920, 234.1\n' * (PROBE_UPDATES+5))
    log.write_text(per_iteration * (PROBE_UPDATES-1))
    with pytest.raises(ValueError, match='measured full updates'):
        parse_capacity(log,samples,1000,arm='mirror')
    log.write_text(per_iteration * PROBE_UPDATES)
    result = parse_capacity(log,samples,1000,arm='mirror')
    assert result['peak_mib'] == 80000 and result['capacity_mib'] == 81920
    assert result['steady_iteration_seconds_p90'] == 6
    assert result['learning_seconds_median'] == .8
    assert result['overhead_seconds'] == 1000 - 6*(PROBE_UPDATES-4)
    with pytest.raises(ValueError, match='path logging'):
        parse_capacity(log,samples,1000,arm='control')


def test_screen_is_not_a_partial_or_formal_pass():
    keys = [terrain.case_id(r,s) for r in terrain.routes() if r.name in ROUTES for s in terrain.SPEEDS]
    tracking = {'macro':{'linear_error':{'error':.13},'angular_error':{'error':.067}},'overall_survival':.98}
    arms = {a:{'tracking':{str(s):tracking for s in terrain.SEEDS},'posture':{'accepted':True,'accepted_runs':28}}
            for a in ARMS}
    comparisons = {str(s):{k:{'mirror_gain_vs_control':.15,'successes':{'mirror':256,'control':250,'reference':254},
                              'trials':256} for k in keys} for s in terrain.SEEDS}
    assert assess_screen(arms,comparisons)['mechanism_screen_passed']
    comparisons[str(terrain.SEEDS[1])][next(k for k in keys if k.startswith(ROUTES[0]))]['mirror_gain_vs_control'] = .09
    assert not assess_screen(arms,comparisons)['mechanism_screen_passed']
    comparisons.pop(str(terrain.SEEDS[1]))
    with pytest.raises(ValueError, match='both layouts'):
        assess_screen(arms,comparisons)
