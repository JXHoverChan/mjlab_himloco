"""Reusing expensive evidence requires the same numerical code and passed gates."""
import json
from pathlib import Path
import pytest
from src.experiment_control.preflight_reuse import verify_completed_preflight, sha, THIS_MODULE


@pytest.fixture
def preflight(tmp_path, monkeypatch):
    from scripts import run_lp_acrl_cycle
    monkeypatch.setattr(run_lp_acrl_cycle, 'validate_runtime_provenance', lambda _: None)
    root, old = tmp_path/'current', tmp_path/'previous'
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    names = ['scripts/run_blind_locomotion_campaign.py', 'scripts/run_lp_acrl_cycle.py', 'src/terrain_bank.py']
    hashes = {}
    for name in names:
        for path in (root/name, old/'source_at_launch'/name):
            path.parent.mkdir(parents=True, exist_ok=True); path.write_text(name)
        hashes[name] = sha(root/name)
    (root/THIS_MODULE).parent.mkdir(parents=True, exist_ok=True); (root/THIS_MODULE).write_text('control module')
    write(old/'source_hashes.json', hashes)
    stages = ['geometry_proof', 'precision_contract', 'policy_chain_probe', 'capacity_12288', 'capacity_16384', 'initial_state_admission']
    write(old/'state.json', dict(status='failed', stage='initial_checkpoint_validation', completed_updates=0,
          startup_verified=False, version='2.14', seed=42, exit_codes={**dict.fromkeys(stages, 0), 'initial_checkpoint_validation': 1}))
    write(old/'plan.json', dict(contract_sha256='goal', capacity_cases=[12288, 16384]))
    checkpoint = tmp_path/'checkpoint.pt'; checkpoint.write_bytes(b'weights')
    for mode in stages[1:-1]:
        count = 16384 if mode == 'capacity_16384' else 12288
        result = dict(status='passed', num_envs=count, seed=42, all_sensors_and_diagnostics=True,
                      rollout_steps=24, optimizer_epochs=5, minibatches=8, updates=[{}]*5)
        if mode == 'policy_chain_probe':
            result.update(checkpoint_sha256=sha(checkpoint), policy_parameters_and_normalizers_unchanged=True,
                          previous_action_history_max_error=0, counted_states=12288*240)
        write(old/mode/'result.json', result); write(old/mode/'runtime.json', {})
        write(old/(mode+'.command.json'), {'argv':['server', '--num-envs', str(count)]})
    write(old/'admission/result.json', dict(status='passed', num_envs=16384, terminate_body_ground_contact=True,
          body_ground_failed_episodes=10, body_ground_nonfailures=0))
    write(old/'admission/runtime.json', {}); write(old/'initial_state_admission.command.json', {})
    write(old/'capacity_selection.json', dict(chosen_num_envs=16384))
    kwargs=dict(source_files=[root/name for name in names+[THIS_MODULE]], seed=42,
                env_counts=[12288,16384], version='2.14', contract_sha256='goal')
    return root, old, checkpoint, kwargs


def test_control_only_repair_reuses_passed_gates_but_requires_new_checkpoint_validation(preflight):
    root, old, checkpoint, kwargs = preflight
    (root/'scripts/run_lp_acrl_cycle.py').write_text('repaired control')
    result = verify_completed_preflight(root, old, checkpoint, **kwargs)
    assert result['fresh_checkpoint_validation_required'] is True
    assert result['changed_control_files'] == ['scripts/run_lp_acrl_cycle.py']
    assert [r['num_envs'] for r in result['capacities']] == [12288,16384]


@pytest.mark.parametrize('kind', ['numerical', 'archive', 'incomplete', 'checkpoint', 'new_source'])
def test_changed_or_incomplete_evidence_is_rejected(preflight, kind):
    root, old, checkpoint, kwargs = preflight
    if kind == 'numerical': (root/'src/terrain_bank.py').write_text('changed physics')
    elif kind == 'archive': (old/'source_at_launch/src/terrain_bank.py').write_text('changed archive')
    elif kind == 'incomplete':
        p=old/'state.json'; state=json.loads(p.read_text()); state['exit_codes']['capacity_16384']=1; p.write_text(json.dumps(state))
    elif kind == 'checkpoint': checkpoint.write_bytes(b'different weights')
    else:
        p=root/'new_numerical_code.py'; p.write_text('new algorithm'); kwargs['source_files'].append(p)
    with pytest.raises(ValueError): verify_completed_preflight(root, old, checkpoint, **kwargs)


@pytest.mark.parametrize('extra_change', [False, True])
def test_version_increment_must_be_label_only(preflight, extra_change):
    root, old, checkpoint, kwargs = preflight
    name = 'src/experiment_control/him_interface_recipe.py'
    original = "VERSION = '2.14'\nMILESTONES = (12001, 16001)\n"
    archived = old/'source_at_launch'/name
    archived.parent.mkdir(parents=True, exist_ok=True)
    archived.write_text(original); (root/name).write_text(original.replace("'2.14'", "'2.15'"))
    if extra_change: (root/name).write_text((root/name).read_text().replace('16001', '16002'))
    p=old/'source_hashes.json'; hashes=json.loads(p.read_text()); hashes[name]=sha(archived); p.write_text(json.dumps(hashes))
    kwargs['source_files'].append(root/name); kwargs['version']='2.15'
    if extra_change:
        with pytest.raises(ValueError, match='beyond its version label'):
            verify_completed_preflight(root, old, checkpoint, **kwargs)
    else:
        result=verify_completed_preflight(root, old, checkpoint, **kwargs)
        assert name in result['changed_control_files']
