"""Recovery reaches the real native worker interface, with all quality gates intact."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.resume_him_objective_assessment import collect_posture


def fixture_owner(tmp_path, *, change=None):
    checkpoint = tmp_path / 'model_22000.pt'
    checkpoint.write_bytes(b'unchanged checkpoint identity')
    result = dict(schema='original-backend-nominal-posture-v2-onset', status='collected',
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        nan_guard_class='TrainingNanGuard', policy_unchanged=True, groups=28,
        runs=[{} for _ in range(28)], num_envs=16384,
        robot_drive_solver_check={'status': 'passed'}, initial_state_check={'status': 'passed'},
        cpu_reference_role='physical_model_and_reset_only', accepted=False, accepted_runs=20)
    if change:
        result.update(change)
    calls=[]
    def run(stage, argv, **kwargs):
        assert stage == 'posture_22001'
        assert argv[argv.index('--num-envs')+1] == '16384'
        assert argv[argv.index('--checkpoint')+1] == str(checkpoint)
        assert '--physical-reference-only' in argv
        assert kwargs == {'timeout_seconds':1200}
        path = tmp_path / stage
        path.mkdir()
        (path/'posture_quality.json').write_text(json.dumps(result))
        calls.append(argv)
    owner=SimpleNamespace(posture_reference={'admitted_num_envs':[16384],
        'cpu_reference_directory':str(tmp_path/'physical_reference')},
        state={'selected_num_envs':16384},output=tmp_path,
        args=SimpleNamespace(ledger=tmp_path/'gpu_ledger.json'),run=run,publish=lambda:None)
    return owner,checkpoint,calls


def test_failed_quality_is_recorded_not_suppressed_or_retrained(tmp_path):
    owner,checkpoint,calls=fixture_owner(tmp_path)
    collect_posture(owner,22001,checkpoint)
    record=owner.state['posture_assessments']['22001']
    assert record['accepted'] is False and record['accepted_runs']==20
    assert len(calls)==1
    assert '-m' in calls[0] and 'scripts.diagnose_flat_posture' in calls[0]
    assert not any('train' == v for v in calls[0])


@pytest.mark.parametrize('change', [
    {'schema':'wrong'}, {'status':'partial'}, {'checkpoint_sha256':'wrong'},
    {'nan_guard_class':'NoGuard'}, {'policy_unchanged':False}, {'groups':27},
    {'runs':[{}]}, {'num_envs':512}, {'robot_drive_solver_check':{'status':'failed'}},
    {'initial_state_check':{'status':'failed'}}, {'cpu_reference_role':'policy_target'},
])
def test_no_weakening_of_original_posture_gate(tmp_path,change):
    owner,checkpoint,_=fixture_owner(tmp_path,change=change)
    with pytest.raises(RuntimeError,match='evidence is incomplete'):
        collect_posture(owner,22001,checkpoint)
    assert 'posture_assessments' not in owner.state


def test_batch_mismatch_is_rejected_before_worker(tmp_path):
    owner,checkpoint,calls=fixture_owner(tmp_path)
    owner.state['selected_num_envs']=512
    with pytest.raises(RuntimeError,match='differs from reviewed admission'):
        collect_posture(owner,22001,checkpoint)
    assert calls==[]
