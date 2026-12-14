import numpy as np
import pytest

from src.benchmarks import him_traversal as p
from src.benchmarks import him_traversal_challenge as challenge


def test_matched_random_approach_has_complete_stratification_and_separate_namespace():
    plan = challenge.protocol_contract()
    assert len(plan['cases']) == 12
    assert set(plan['target_cases']) == {'gap_40cm_v0.5', 'gap_40cm_v0.8', 'platform_30cm_v0.5', 'platform_30cm_v0.8'}
    assert plan['target_success_rate_each_case'] == .90
    assert p.protocol_contract()['version'] != plan['version']
    for seed in p.SEEDS:
        layout = challenge.trial_layout(seed)
        assert layout.shape == (256, 2)
        signed_distance = p.APPROACH_M - layout[:, 0].astype('float64')
        assert (signed_distance > 1.).all() and (signed_distance < 3.).all()
        assert np.array_equal(np.sort(np.floor((signed_distance-1.)*128)), np.arange(256))
        assert np.array_equal(layout, challenge.trial_layout(seed))
        assert np.max(np.abs(layout[:, 1])) <= .12
    assert not np.array_equal(*(challenge.trial_layout(s) for s in p.SEEDS))
    with pytest.raises(ValueError, match='Unregistered'):
        challenge.trial_layout(42)
    r = next(r for r in p.routes() if r.name == 'gap_40cm')
    args = (r, p.SEEDS[0], p.case_id(r, .5), 0, 'init', 'command', 'physics')
    assert challenge.trial_key(*args) != p.trial_key(*args)


def fixture(route, *, later_contact=None, break_hold=False):
    n = p.SETTLE_STEPS + p.ACTIVE_STEPS
    data = np.zeros((n, len(p.TRACE_FIELDS)), dtype=np.float32)
    data[:, 3] = 1.
    edge = route.gates[0]
    start = p.SETTLE_STEPS + 1
    data[start:, 0] = edge + p.LANDING_MARGIN_M + .1
    data[start-1, 0] = edge + .05
    data[start-1, 5:10] = [1., edge + .1, 0., route.destination_height, 30.]
    data[-1, 0] = 8.05
    if later_contact is not None:
        data[start+5, 5:10] = [1., edge + .40, 0., route.destination_height + later_contact, 25.]
    if break_hold:
        data[start+8, 0] = edge + .05
    return data


@pytest.mark.parametrize('kind', ['gap_40cm', 'platform_30cm'])
def test_recovery_requires_far_ground_support_in_final_hold_not_only_first_touch(kind):
    route = next(r for r in p.routes() if r.name == kind)
    data = fixture(route)
    assert p.score_trace(route, data, len(data), 0.)['success']
    new = challenge.score_trace(route, data, len(data), 0.)
    assert new['crossings'] == 1 and not new['success']
    assert new['failures'] == ['deadline'] and not new['recovery_support_observed']
    data = fixture(route, later_contact=0.)
    # No continuous support, prescribed gait, or fixed attitude is required.
    assert np.sum(data[:, 5]) == 2 and challenge.score_trace(route, data, len(data), 0.)['success']
    data = fixture(route, later_contact=.03)
    assert not challenge.score_trace(route, data, len(data), 0.)['success']
    data = fixture(route, later_contact=0., break_hold=True)
    assert not challenge.score_trace(route, data, len(data), 0.)['success']


def test_recovery_cannot_hide_preexisting_body_collision_or_move_first_terminal():
    route = next(r for r in p.routes() if r.name == 'gap_40cm')
    data = fixture(route, later_contact=0.)
    stop = p.SETTLE_STEPS + 10
    data[stop, 4] = 20.
    with pytest.raises(ValueError, match='first'):
        challenge.score_trace(route, data, len(data), 0.)
    result = challenge.score_trace(route, data, stop+1, 0.)
    assert result['failures'] == ['body_contact'] and not result['success']


def test_first_touch_inside_recovery_zone_is_not_its_own_witness_and_failure_wins_tie():
    route = next(r for r in challenge.routes() if r.name == 'gap_40cm')
    data = fixture(route)
    start = p.SETTLE_STEPS + 1
    touch = data[start-1,5:10].copy()
    data[start-1,5:10] = 0.
    data[start,5:10] = touch
    data[start:,0] = 8.05
    assert challenge.score_trace(route,data,len(data),0.)['failures'] == ['deadline']
    data[start+1,5:10] = touch
    stop = start+p.LANDING_STEPS-1
    with pytest.raises(ValueError,match='first'):
        challenge.score_trace(route,data,len(data),0.)
    assert challenge.score_trace(route,data,stop+1,0.)['success']
    data[stop,4] = 20.
    assert challenge.score_trace(route,data,stop+1,0.)['failures'] == ['body_contact']


def test_batched_replay_retains_settle_failure_and_masks_only_unrecorded_tail():
    route = next(r for r in challenge.routes() if r.name == 'platform_30cm')
    successful = fixture(route,later_contact=0.)
    a = np.stack([successful, successful],axis=1)
    a[2,1,11] = 1
    a[3:,1] = np.nan  # this world has no further physical episode in this archive
    rows = challenge.score_batch(route,a,[len(a),3],[0.,0.])
    assert rows[0]['success']
    assert rows[1]['failures'] == ['unexpected_env_end'] and rows[1]['max_forward_m'] is None
    with pytest.raises(ValueError,match='nonfinite'):
        challenge.score_batch(route,a,[len(a),4],[0.,0.])


def test_actual_contact_reduction_prefers_loaded_destination_over_further_wall_and_reports_overflow():
    import torch
    from src.benchmarks.him_traversal_challenge_runtime import summarize_contacts

    r = next(r for r in challenge.routes() if r.name=='platform_30cm')
    origin = torch.tensor([[-5.,3.2,0.]])
    pos = origin[:,None,:]+torch.tensor([[[2.6,0.,.3],[2.9,0.,.3],[3.1,0.,.5],[3.3,0.,.3]]])
    force = torch.tensor([[[15.,0.,0.],[90.,0.,0.],[100.,0.,0.],[0.,20.,0.]]])
    normal = torch.tensor([[[0.,0.,-1.],[1.,0.,0.],[0.,0.,-1.],[0.,0.,-1.]]])
    found = torch.full((1,4),4.)
    has,where,load,pit,invalid=summarize_contacts(r,origin,found,force,pos,normal)
    assert has.item() and not pit.item() and not invalid.item()
    assert where[0].tolist() == pytest.approx([2.6,0.,.3]) and load.item() == 15.
    found[0,0] = 5.
    assert summarize_contacts(r,origin,found,force,pos,normal)[-1].item()
    found[0,0] = 4.
    normal[0,2,2] = torch.nan
    assert summarize_contacts(r,origin,found,force,pos,normal)[-1].item()


def test_torch_terminal_and_numpy_replay_share_order_at_the_recovery_margin():
    import torch
    r = next(r for r in challenge.routes() if r.name=='gap_40cm')
    d=fixture(r,later_contact=0.)
    start=p.SETTLE_STEPS+1
    d[start:-1,0] = 2.75  # exact declared margin, inclusive in float32
    t = torch.from_numpy(d)
    state=challenge.Progress(torch.zeros(1,dtype=torch.bool),torch.zeros(1,dtype=torch.long),torch.zeros(1,dtype=torch.bool))
    for k,frame in enumerate(t):
        state,success,terminal,_=challenge.advance(r,state,frame[None,:],k,torch.zeros(1))
        assert terminal.item() is (k==len(d)-1)
    assert success.item() and challenge.score_trace(r,d,len(d),0.)['success']
