"""CPU-only safety and reporting contracts for the bounded capacity sweep."""
import hashlib
import json

import pytest

from scripts import benchmark_lp_capacity as capacity


def test_capacity_plan_is_not_fixed_to_6144_and_rejects_invalid_counts():
    assert capacity.plan_cases([4096,8192,16384],4096) == [
        ('atlas',4096),('bank',4096),('bank',8192),('bank',16384)]
    for counts in ([0],[6144,6144],[]):
        with pytest.raises(ValueError):capacity.plan_cases(counts,6144)


def gate(tmp_path, monkeypatch):
    monkeypatch.setattr(capacity,'ROOT',tmp_path)
    source=tmp_path/'source.py'
    source.write_text('exact tested source\n')
    value={'status':'passed','patch_size_m':128.,'levels':10,'steps':32,
           'positions':['center','interior','x_minus','x_plus','y_minus','y_plus'],
           'authored_geometry_and_assets_match':True,'contact_pairs_verified':True,
           'partial_reset_preserves_other_worlds':True,'disk_assets_reloaded':True,
           'heightfield_asset_cache':str(tmp_path/'heightfield_assets'),
           'source_sha256':{'source.py':hashlib.sha256(source.read_bytes()).hexdigest()}}
    path=tmp_path/'result.json';path.write_text(json.dumps(value))
    return path,source,value


def test_capacity_gate_requires_matching_physics_and_source(tmp_path, monkeypatch):
    path,source,value=gate(tmp_path,monkeypatch)
    assert capacity.validate_gate(path,128.) == value
    with pytest.raises(ValueError):capacity.validate_gate(path,32.)
    source.write_text('different source\n')
    with pytest.raises(ValueError,match='Source changed'):capacity.validate_gate(path,128.)


@pytest.mark.parametrize('field,value',[('status','failed'),('steps',1),
    ('contact_pairs_verified',False),('partial_reset_preserves_other_worlds',False)])
def test_capacity_gate_rejects_incomplete_correctness(tmp_path,monkeypatch,field,value):
    path,_,data=gate(tmp_path,monkeypatch)
    data[field]=value;path.write_text(json.dumps(data))
    with pytest.raises(ValueError):capacity.validate_gate(path,128.)


def test_body_ground_gate_rejects_legacy_proof_or_missing_source(tmp_path,monkeypatch):
    path,_,data=gate(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='different body-ground'):
        capacity.validate_gate(path,128.,terminate_body_ground_contact=True)
    data['terminate_body_ground_contact']=True
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='lacks source fingerprints'):
        capacity.validate_gate(path,128.,terminate_body_ground_contact=True)
    for name in ('src/tasks/velocity/config/go2/env_cfgs.py','src/tasks/velocity/mdp/terminations.py',
                 'scripts/check_terrain_bank.py'):
        source=tmp_path/name
        source.parent.mkdir(parents=True,exist_ok=True)
        source.write_text('paired test source\n')
        data['source_sha256'][name]=capacity.sha(source)
    path.write_text(json.dumps(data))
    assert capacity.validate_gate(path,128.,terminate_body_ground_contact=True) == data


def test_capacity_report_compares_effective_throughput_not_gpu_fill(tmp_path):
    state={'status':'complete','cases':[
        {'representation':'atlas','num_envs':6144,'status':'complete','gpu_peak_mib':10000,
         'result':{'status':'complete','median_rollout_seconds':8.,'env_steps_per_second':18432}},
        {'representation':'bank','num_envs':12288,'status':'complete','gpu_peak_mib':15000,
         'result':{'status':'complete','median_rollout_seconds':4.,'env_steps_per_second':73728}}]}
    capacity.publish(tmp_path,state)
    report=(tmp_path/'report.md').read_text()
    assert '4.00x' in report
    assert '500 ms' in report and '不是连续瞬时峰值' in report
    assert json.loads((tmp_path/'state.json').read_text()) == state


def test_geometry_proof_covers_the_selected_reward_measurements(tmp_path,monkeypatch):
    path,_,data=gate(tmp_path,monkeypatch)
    data.update(reward_profile='paper_aligned',
        compared_raycast_sensors=['terrain_scan','foot_height_scan'],
        max_errors={'terrain_scan':0.,'foot_height_scan':0.})
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='all required raycasts'):
        capacity.validate_gate(path,128.,reward_profile='paper_aligned')
    data['compared_raycast_sensors'].append('him_base_height_scan')
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='all required raycasts'):
        capacity.validate_gate(path,128.,reward_profile='paper_aligned')
    data['max_errors']['him_base_height_scan']=0.
    path.write_text(json.dumps(data))
    assert capacity.validate_gate(path,128.,reward_profile='paper_aligned')==data
    with pytest.raises(ValueError,match='actual reward profile'):
        capacity.validate_gate(path,128.,reward_profile='planar_v3_balanced_yaw')
