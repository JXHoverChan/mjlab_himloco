import json
from pathlib import Path
import pytest
from src.experiment_control.verified_reuse import CORE, CONTROL, VERSIONED, sha, verify_reusable_campaign


def fixture(tmp):
    root,old=tmp/'new',tmp/'old'
    checkpoint=tmp/'checkpoint.pt';checkpoint.write_bytes(b'weights')
    hashes={}
    for name in (*CORE,CONTROL,VERSIONED):
        p=root/name;q=old/'source_at_launch'/name
        p.parent.mkdir(parents=True,exist_ok=True);q.parent.mkdir(parents=True,exist_ok=True)
        content='VERSION="2.1"\n' if name==VERSIONED else name+'\n'
        q.write_text(content);p.write_text(content);hashes[name]=sha(q)
    (root/VERSIONED).write_text('VERSION="2.2"\n')
    (root/CONTROL).write_text('explicit verified reuse\n')
    (old/'source_hashes.json').write_text(json.dumps(hashes))
    state=dict(version='2.1',status='failed',stage='capacity_24576',completed_updates=0,
        exit_codes={'precision_contract':0,'policy_chain_probe':0,'capacity_12288':0})
    (old/'state.json').write_text(json.dumps(state))
    for mode in ('precision_contract','policy_chain_probe','capacity_12288'):
        p=old/mode;p.mkdir()
        result=dict(status='passed',num_envs=12288,checkpoint_sha256=sha(checkpoint),
            policy_parameters_and_normalizers_unchanged=True,previous_action_history_max_error=0.,counted_states=12288*240,
            all_sensors_and_diagnostics=True,rollout_steps=24,minibatches=8,optimizer_epochs=5,updates=[{}]*5)
        (p/'result.json').write_text(json.dumps(result))
        (old/(mode+'.command.json')).write_text(json.dumps({'argv':['worker','--num-envs','12288']}))
    (old/'capacity_24576.log').write_text('convex_narrowphase\nFailed to allocate 301989888 bytes')
    return root,old,checkpoint


def test_exact_core_and_version_label_only_reuse(tmp_path):
    r=verify_reusable_campaign(*fixture(tmp_path),current_version='2.2')
    assert r['status']=='passed'
    assert set(r['changed_control_only'])=={CONTROL,VERSIONED}
    assert r['all_old_source_digests_checked']==len(CORE)+2


@pytest.mark.parametrize('changed', [CORE[0],CORE[1],CORE[3],CORE[-1],VERSIONED])
def test_any_worker_physics_policy_or_nonversion_change_rejected(tmp_path,changed):
    root,old,c=fixture(tmp_path)
    (root/changed).write_text('different actual computation')
    with pytest.raises(ValueError,match='changed'):verify_reusable_campaign(root,old,c,current_version='2.2')


def test_failed_evidence_never_silently_reexecuted_or_reused(tmp_path):
    root,old,c=fixture(tmp_path)
    p=old/'policy_chain_probe/result.json';r=json.loads(p.read_text());r['status']='failed';p.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='failed'):verify_reusable_campaign(root,old,c,current_version='2.2')
