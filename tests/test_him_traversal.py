import numpy as np
import pytest

from src.benchmarks.him_traversal import (ACTIVE_STEPS, LANDING_STEPS, ROUTE_LENGTH, SETTLE_STEPS,
    TRACE_FIELDS, box_profile, case_id, protocol_contract, routes, score_trace, trial_layout)


def get(name):
    return next(r for r in routes() if r.name==name)


def test_prespecified_population_and_geometry():
    contract=protocol_contract()
    assert len(set(contract['cases']))==42
    assert set(contract['hard_tier_prespecified_cases'])<=set(contract['cases'])
    stairs=get('stairs_25cm_down'); steps=box_profile(stairs)
    assert len(stairs.gates)==8 and steps[2][2]==-.5
    assert np.allclose(np.diff(stairs.gates),.3)
    assert box_profile(get('gap_40cm'))[1]==(2.,2.4,-1.25)
    assert box_profile(get('platform_30cm'))[-1][2]==.3
    layout=trial_layout(stairs,20261010)
    assert layout.shape==(256,2) and np.array_equal(layout,trial_layout(stairs,20261010))
    assert not np.array_equal(layout,trial_layout(stairs,20261110))


def trace(size):
    a=np.zeros((size,len(TRACE_FIELDS)),dtype='float64')
    a[:,3]=1.
    return a


def test_traversal_cannot_be_only_signed_base_distance():
    r=get('blocks_20cm')
    x=trace(SETTLE_STEPS+ACTIVE_STEPS)
    a=x[-1,:]; a[0]=ROUTE_LENGTH
    assert score_trace(r,x,len(x),0.)['failures']==['deadline']
    a[5:10]=[1,8.1,0,0,60.]
    assert score_trace(r,x,len(x),0.)['success']
    a[4]=12.
    assert score_trace(r,x,len(x),0.)['failures']==['body_contact','deadline']


def test_platform_requires_actual_top_support_and_recovery():
    r=get('platform_30cm')
    x=trace(SETTLE_STEPS+ACTIVE_STEPS)
    x[-LANDING_STEPS:,0]=3.
    x[-LANDING_STEPS:,5:10]=[1,3,0,0,50.]
    x[-1,0]=ROUTE_LENGTH
    assert not score_trace(r,x,len(x),0.)['success']
    x[-LANDING_STEPS:,8]=.3
    assert score_trace(r,x,len(x),0.)['success']
    x[-LANDING_STEPS,0]=2.1
    assert not score_trace(r,x,len(x),0.)['success']


def test_first_failure_is_terminal_no_reset_or_second_episode():
    r=get('gap_40cm')
    x=trace(SETTLE_STEPS+1)
    x[-1,10]=1.
    assert score_trace(r,x,len(x),0.)['failures']==['pit_entry']
    with pytest.raises(ValueError,match='first'):
        score_trace(r,np.vstack((x,trace(1))),len(x)+1,0.)
