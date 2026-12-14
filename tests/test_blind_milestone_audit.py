import math

import pytest

from scripts.audit_blind_locomotion_milestones import paired_case, score_floor


def test_failure_only_bound_preserves_the_full_population_denominator():
    rows = [{"survival": 1, "linear_error": .20}, {"survival": 0, "linear_error": .50}]
    result = score_floor(rows, "linear_error")
    assert result["trials"] == 2 and result["failures"] == 1
    assert result["error"] == pytest.approx(.35)
    assert result["failure_only_lower_bound"] == pytest.approx(.10)
    assert result["completed_mean_for_diagnosis"] == pytest.approx(.20)


def test_invalid_score_cannot_be_used_for_failure_only_bound():
    with pytest.raises(ValueError, match="finite nonnegative"):
        score_floor([{"survival": 0, "linear_error": math.inf}], "linear_error")


def trial(test, *, vx=1.5, failure="", linear=.20):
    return {"condition": "slopes_combined_r2", "repeat": 0, "test": test, "terrain": "slope4",
            "level": 4, "initial_sha": f"init{test}", "command_sha": f"cmd{test}",
            "cmd_vx": vx, "cmd_vy": .0, "cmd_yaw": 1.5, "failure": failure,
            "survival": int(not failure), "linear_error": linear,
            "samples": 500 if not failure else 250, "end_time_s": 10. if not failure else 5.}


CASE = {"velocity_type": "combined", "range_scale": 2}


def test_paired_decomposition_keeps_failures_and_replays_original_id():
    old = [trial(0), trial(1, vx=.9, failure="thigh_contact", linear=.4)]
    new = [trial(0, failure="patch_exit,tilt", linear=.5), trial(1, vx=.9, linear=.1)]
    result = paired_case(old, new, CASE, ("linear_error",))
    by_region = {p["region"]: p for p in result["parts"]}
    high = by_region["combined_r2_high_vx_and_yaw"]
    other = by_region["combined_r2_other"]
    assert high["survival_transition"] == "1->0" and other["survival_transition"] == "0->1"
    assert high["error_delta_sum"]["linear_error"] == pytest.approx(.3)
    assert other["error_delta_sum"]["linear_error"] == pytest.approx(-.3)
    assert len(result["high_command_patch_exit_pairs"]) == 1
    assert result["high_command_patch_exit_pairs"][0]["test"] == 0


def test_paired_decomposition_rejects_same_seed_different_initial_state():
    old = [trial(0)]
    new = [trial(0) | {"initial_sha": "changed"}]
    with pytest.raises(ValueError, match="identity differs"):
        paired_case(old, new, CASE, ("linear_error",))


def test_equal_update_candidate_contrast_partitions_patch_exit_and_success():
    from scripts.audit_blind_locomotion_milestones import compare_stages
    name = 'slopes_combined_r2'
    base = [trial(0, vx=.9, failure='patch_exit', linear=.6), trial(1, linear=.3)]
    candidate = [trial(0, vx=.9, linear=.2), trial(1, linear=.1)]
    for cohort in (base, candidate):
        for row in cohort:
            row['angular_error'] = .1
    manifest = {'protocol_sha256': 'p', 'execution_sha256': 'e', 'compiled_physics': {},
                'protocol': {'conditions': [CASE | {'name': name}]}}
    def stage(rows, update, sha, seed=13):
        cells = [{'metric': m, 'condition': name} for m in ('linear_error','angular_error')]
        macro = {c['metric']: {'error': score_floor(rows,c['metric'])['error']} for c in cells}
        return ({'checkpoint_sha256': sha, 'updates': update, 'evaluation_seed': seed,
                 'cells': cells, 'macro': macro, 'trial_count': len(rows)}, manifest, {name: rows})
    before, after = stage(base,501,'before'), stage(candidate,501,'after')
    report = compare_stages(before, after, equal_updates=True)
    assert report['paired_trials'] == 2
    assert report['macro_delta']['linear_error'] == pytest.approx(-.3)
    assert report['by_condition'][name]['patch_exit_pairs'][0]['test'] == 0
    assert report['by_condition'][name]['high_command_patch_exit_pairs'] == []
    assert {p['survival_transition'] for p in report['by_condition'][name]['parts']} == {'0->1','1->1'}
    with pytest.raises(ValueError, match='chronological'):
        compare_stages(before,after)
    with pytest.raises(ValueError, match='equal successful'):
        compare_stages(before,stage(candidate,2001,'after'),equal_updates=True)
    with pytest.raises(ValueError, match='evaluation seeds'):
        compare_stages(before,stage(candidate,501,'after',seed=14),equal_updates=True)
