"""Behavioral checks: normal alternating support passes, long unloading fails."""
import numpy as np
import pytest
from src.experiment_control.posture_quality import FlatPostureCriteria, assess_flat_posture


def trace(*, held_leg=None, command=(.3, 0., 0.)):
    time=np.arange(0.,20.,.02)
    subtime=np.arange(.005,20.0001,.005)
    phase=(np.floor(subtime/.25).astype(int)%2).astype(bool)
    supported=np.stack((phase,~phase,~phase,phase),axis=1)
    if command==(0.,0.,0.): supported[:]=True
    if held_leg is not None: supported[(subtime>=4)&(subtime<14),held_leg]=False
    forces=supported.astype(float)*75.
    clearance=np.zeros((len(time),4))
    if held_leg is not None: clearance[(time>=4)&(time<14),held_leg]=.30
    return {'time':time,'command':np.tile(command,(len(time),1)),
            'substep_time':subtime,'substep_normal_force':forces,
            'clearance':clearance,'rpy':np.zeros((len(time),3))}


def test_alternating_gait_passes_without_requiring_four_foot_support():
    result=assess_flat_posture(trace(),physics_dt=.005,standing=False)
    assert result['accepted']
    assert all(.24<=v['longest_no_contact_s']<=.26 for v in result['legs'].values())


@pytest.mark.parametrize('leg',range(4))
def test_any_leg_held_up_for_seconds_is_rejected(leg):
    result=assess_flat_posture(trace(held_leg=leg),physics_dt=.005,standing=False)
    assert not result['accepted']
    issue=result['issues']
    assert any(i['metric']=='longest_no_contact_s' and i['leg']==('FL','FR','RL','RR')[leg] for i in issue)
    assert any(i['metric']=='load_share' for i in issue)


def test_standing_and_motion_have_different_support_acceptance():
    assert assess_flat_posture(trace(command=(0.,0.,0.)),physics_dt=.005,standing=True)['accepted']
    with pytest.raises(ValueError,match='standing'):
        assess_flat_posture(trace(),physics_dt=.005,standing=True)


def test_missing_substeps_and_nonfinite_data_cannot_pass():
    data=trace(); data['substep_time'][20]+=.001
    with pytest.raises(ValueError,match='clock'):assess_flat_posture(data,physics_dt=.005,standing=False)
    data=trace();data['clearance'][300,0]=np.nan
    with pytest.raises(ValueError,match='finite'):assess_flat_posture(data,physics_dt=.005,standing=False)


def test_contract_rejects_invalid_thresholds():
    with pytest.raises(ValueError):FlatPostureCriteria(max_swing_s=-1)


@pytest.mark.parametrize('leg', range(4))
def test_motion_onset_unloading_cannot_hide_before_the_settled_window(leg):
    from src.experiment_control.posture_quality import assess_flat_posture_with_onset
    data = trace()
    data['time'] += .02  # Match the collector's post-step clock.
    moving = (data['time'] > 2 + 1e-9) & (data['time'] <= 14 + 1e-9)
    data['command'][~moving] = 0
    unloaded = (data['substep_time'] >= 2.085 - 1e-9) & (data['substep_time'] < 4.24 - 1e-9)
    data['substep_normal_force'][unloaded, leg] = 0
    assert assess_flat_posture(data, physics_dt=.005, standing=False)['accepted']
    result = assess_flat_posture_with_onset(data, physics_dt=.005, standing=False)
    assert not result['accepted']
    assert result['settled_window_assessment']['accepted']
    assert result['window_s'] == [2., 14.]
    row = result['legs'][('FL', 'FR', 'RL', 'RR')[leg]]
    assert row['longest_no_contact_s'] >= 2.15
    assert any(i['metric'] == 'longest_no_contact_s' and
               i['window'] == 'command_including_onset' for i in result['issues'])


def test_normal_start_and_stop_schedule_still_passes_onset_assessment():
    from src.experiment_control.posture_quality import assess_flat_posture_with_onset
    data = trace()
    data['time'] += .02  # Match the collector's post-step clock.
    moving = (data['time'] > 2 + 1e-9) & (data['time'] <= 14 + 1e-9)
    data['command'][~moving] = 0
    assert assess_flat_posture_with_onset(data, physics_dt=.005, standing=False)['accepted']
    standing = trace(command=(0., 0., 0.))
    standing['time'] += .02
    result = assess_flat_posture_with_onset(standing, physics_dt=.005, standing=True)
    assert result['accepted'] and result['window_s'] == [2., 20.]
