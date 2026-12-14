"""CPU admission tests: no training, retry, counter reset, or numerical-code swap."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from scripts.resume_blind_locomotion_assessment import validate_review, sha


@pytest.fixture
def recovery(tmp_path):
    root=tmp_path/'2.16';old=tmp_path/'2.15';campaign=tmp_path/'failed';campaign.mkdir()
    def write(p,data):
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(data) if isinstance(data,(list,dict)) else data)
    files={'scripts/diagnose_flat_posture.py':'old posture entry',
        'src/experiment_control/him_interface_recipe.py':"VERSION = '2.15'\nACTION_CLIP = 100.0\n",
        'src/physics.py':'unchanged numerical code'}
    hashes={}
    for n,value in files.items():
        write(old/n,value);write(root/n,value);write(campaign/'source_at_launch'/n,value)
        hashes[n]=sha(old/n)
    write(root/'scripts/diagnose_flat_posture.py','reviewed saved-interface replay')
    recipe='src/experiment_control/him_interface_recipe.py'
    write(root/recipe,files[recipe].replace('2.15','2.16'))
    write(campaign/'source_hashes.json',hashes)
    checkpoint=tmp_path/'run/model_12000.pt';write(checkpoint,'completed weights')
    write(checkpoint.parent/'params/agent.yaml','clip_actions: 100.0')
    write(checkpoint.parent/'params/env.yaml','saved environment')
    write(campaign/'posture_12001.log','Policy history or action clipping differs')
    for n in ['posture_reference.json','initial_state_proof.json']:
        write(tmp_path/n,{})
    state=dict(version='2.15',status='failed',stage='posture_12001',completed_updates=12001,
        driver_pid=123,child_pid=None,seed=42,selected_num_envs=16384,checkpoint=str(checkpoint),
        preflight_complete=True,startup_verified=True,source_root=str(old),
        exit_codes={'train_12001':0,'checkpoint_12001':0,'eval_12001_seed20261010':0,
            'eval_12001_seed20261010_verify':0,'posture_12001':1})
    write(campaign/'state.json',state)
    write(tmp_path/'ledger.json',{'jobs':[],'candidate_configurations':['candidate-five']})
    names=[campaign/'state.json',checkpoint,campaign/'source_hashes.json',
        tmp_path/'posture_reference.json',tmp_path/'initial_state_proof.json',
        checkpoint.parent/'params/agent.yaml',checkpoint.parent/'params/env.yaml',campaign/'posture_12001.log']
    review=dict(schema='blind-assessment-recovery-v1',version='2.16',previous_state=str(campaign/'state.json'),
        completed_updates=12001,seed=42,num_envs=16384,checkpoint=str(checkpoint),
        checkpoint_sha256=sha(checkpoint),max_wall_hours=1.,
        posture_reference=str(tmp_path/'posture_reference.json'),
        initial_state_proof=str(tmp_path/'initial_state_proof.json'),
        previous_source_manifest=str(campaign/'source_hashes.json'),ledger=str(tmp_path/'ledger.json'),
        configuration_id='candidate-five',bound_artifacts_sha256={str(n):sha(n) for n in names},
        reviewed_source_changes={n:{'previous_sha256':hashes[n],'new_sha256':sha(root/n),'reason':'reviewed fix'}
            for n in ['scripts/diagnose_flat_posture.py',recipe]})
    return root,old,campaign,state,review


def test_completed_checkpoint_assessment_recovery_is_admitted_without_training(recovery):
    root,old,campaign,state,review=recovery
    assert validate_review(review,root,process_alive=lambda _:False)==state


@pytest.mark.parametrize('change', ['live','hold','weights','numerical_source','old_snapshot','recipe','reservation','counter','seed','parallel','missing_binding'])
def test_recovery_never_bypasses_runtime_counter_source_or_user_hold(recovery,change):
    root,old,campaign,state,review=recovery
    alive=lambda _:False
    if change=='live':alive=lambda _:True
    elif change=='hold':(campaign/'STOP').touch()
    elif change=='weights':Path(review['checkpoint']).write_text('changed')
    elif change=='numerical_source':(root/'src/physics.py').write_text('changed')
    elif change=='old_snapshot':(campaign/'source_at_launch/src/physics.py').write_text('changed')
    elif change=='recipe':
        p=root/'src/experiment_control/him_interface_recipe.py';p.write_text(p.read_text().replace('100.0','1.0'))
        review['reviewed_source_changes'][str(p.relative_to(root))]['new_sha256']=sha(p)
    elif change=='reservation':Path(review['ledger']).write_text(json.dumps({'jobs':[{'status':'running'}]}))
    elif change=='counter':review['completed_updates']=10001
    elif change=='seed':review['seed']=43
    elif change=='parallel':review['num_envs']=12288
    elif change=='missing_binding':review['bound_artifacts_sha256'].pop(review['previous_state'])
    with pytest.raises(ValueError):validate_review(review,root,process_alive=alive)
