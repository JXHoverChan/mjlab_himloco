from copy import deepcopy
import numpy as np
import pytest
from src.experiment_control.posture_probe import nominal_plan, admit_quality_hold


def test_full_nominal_schedule_matches_archived_collector_without_resampling():
    p = nominal_plan(16384)
    assert p['schedule'].shape == (16384,1001,3)
    assert not p['schedule'][:,:100].any() and not p['schedule'][:,700:].any()
    assert np.all(p['schedule'][12:16,100:700] == np.array([0,.2,0],dtype=np.float32))
    assert len(set(zip(p['case_ids'],p['seeds']))) == 28
    assert np.all(p['yaws'][::4] == 0)
    assert p['yaws'][1] == np.random.default_rng(1).uniform(-np.pi,np.pi)
    with pytest.raises(ValueError):nominal_plan(27)
    with pytest.raises(ValueError):nominal_plan(16384,dt=.01)


def evidence():
    error="RuntimeError('Signal 2; preserve evidence, no blind restart')"
    return ({'status':'failed','error':error,'child_pid':None,'completed_updates':16001,'checkpoint':'/run/model_16000.pt'},
            {'actual_error':error,'supervisor_exited':True,'user_hold_claimed':False,'checkpoint_sha256':'abc',
             'cause':'intentional evidence-backed controller transition to posture diagnosis'},
            {'accepted':False,'total_runs':28,'gpu_used':False,'checkpoint_sha256':'abc','completed_updates':16001})


def test_only_the_documented_controller_transition_is_admitted():
    state,receipt,quality=evidence()
    assert admit_quality_hold(state,receipt,quality,driver_alive=False,child_alive=False,user_hold=False)==state['checkpoint']
    for key in ('driver_alive','child_alive','user_hold'):
        flags=dict(driver_alive=False,child_alive=False,user_hold=False);flags[key]=True
        with pytest.raises(RuntimeError):admit_quality_hold(state,receipt,quality,**flags)
    for field,value in (('status','paused_user'),('error','NaN'),('completed_updates',16000)):
        changed=deepcopy(state);changed[field]=value
        with pytest.raises(RuntimeError):admit_quality_hold(changed,receipt,quality,driver_alive=False,child_alive=False,user_hold=False)
    changed=deepcopy(quality);changed['checkpoint_sha256']='different'
    with pytest.raises(RuntimeError):admit_quality_hold(state,receipt,changed,driver_alive=False,child_alive=False,user_hold=False)


def test_nominal_measurement_configuration_builds_from_saved_training_fields(tmp_path):
    from dataclasses import asdict
    import torch
    from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
    from scripts.diagnose_flat_posture import configuration
    original=HIMloco_Go2_LPACRL_env_cfg()
    cfg=configuration(asdict(original),16384,5,tmp_path)
    assert cfg.sim.nan_guard.enabled and not cfg.auto_reset and not cfg.rewards
    assert cfg.scene.num_envs==16384 and cfg.scene.terrain.terrain_type=='plane'
    assert cfg.scene.env_spacing==cfg.scene.terrain.env_spacing==0.
    assert cfg.scene.sensors[0].track_air_time
    assert not cfg.observations['actor'].enable_corruption
    assert not torch.cuda.is_initialized()


def test_worker_selects_supervised_runtime_before_configuration_imports_mjlab(monkeypatch,tmp_path):
    import scripts.diagnose_flat_posture as worker
    import src.experiment_control.server_runtime as server
    import src.mujoco_warp_runtime as runtime
    try:
        import sim2sim.snapshot as snapshot
    except ModuleNotFoundError:
        import src.snapshot as snapshot
    import sys
    selected=[]
    class ReachedConfiguration(Exception):
        pass
    monkeypatch.setattr(server,'require_server_workspace',lambda *_:None)
    monkeypatch.setattr(server,'require_supervised_job',lambda *a,**k:{'campaign':str(tmp_path)})
    monkeypatch.setattr(runtime,'configure_runtime',lambda:selected.append(True))
    monkeypatch.setattr(snapshot,'read_snapshot',lambda *_:{'observations':{'actor':{'history_length':5}}})
    def configuration(*args):
        assert selected==[True], 'mjlab configuration must not precede dependency selection'
        raise ReachedConfiguration
    monkeypatch.setattr(worker,'configuration',configuration)
    monkeypatch.setattr(sys,'argv',['diagnose_flat_posture','--checkpoint',str(tmp_path/'model.pt'),
        '--cpu-reference',str(tmp_path),'--output-dir',str(tmp_path/'probe'),
        '--ledger',str(tmp_path/'ledger.json'),'--stage','probe','--num-envs','28'])
    with pytest.raises(ReachedConfiguration):worker.main()


def test_initial_reference_uses_declared_named_reset_not_poststep_joint_trace():
    import mujoco
    from scripts.diagnose_flat_posture import check_nominal_initial_states
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="base"><freejoint/>
        <geom type="sphere" size=".1"/>
        <body><joint name="robot/b"/><geom type="sphere" size=".1"/>
          <body><joint name="robot/a"/><geom type="sphere" size=".1"/></body>
        </body>
      </body></worldbody></mujoco>''')
    contract={'action_joint_names':['a','b'],'default_joint_pos':{'a':.9,'b':-.1},
              'initial_root_state':{'pos':[0,0,.32]}}
    q=np.tile(model.qpos0,(2,1));q[:,2]=.32;q[:,7:]=[-.1,.9]
    q[1,3:7]=[np.cos(.5),0,0,np.sin(.5)]
    v=np.zeros((2,model.nv))
    assert check_nominal_initial_states(model,q,v,contract,np.array([0.,1.]))['status']=='passed'
    q[0,7]+=.01
    with pytest.raises(ValueError,match='Nominal reset'):
        check_nominal_initial_states(model,q,v,contract,np.array([0.,1.]))
    with pytest.raises(ValueError):
        check_nominal_initial_states(model,q[:,7:],v,contract,np.array([0.,1.]))


def test_substep_metric_returns_one_scalar_per_environment():
    import torch
    from types import SimpleNamespace
    from scripts.diagnose_flat_posture import capture_substep
    called=[]
    env=SimpleNamespace(posture_trace=SimpleNamespace(capture_substep=lambda:called.append(True)),
        scene={'feet_ground_contact':SimpleNamespace(data=SimpleNamespace(force=torch.ones(28,4,3)))})
    result=capture_substep(env)
    assert result.shape==(28,) and called==[True]
    torch.testing.assert_close(result,torch.full((28,),-4.))


def test_trace_preserves_signed_force_and_converts_the_foot_ground_reaction():
    import torch
    from types import SimpleNamespace
    from scripts.diagnose_flat_posture import Trace
    data=SimpleNamespace(force=torch.tensor([[[1.,2.,-30.],[0.,0.,-40.]]]),
        found=torch.ones(1,2),current_air_time=torch.zeros(1,2))
    env=SimpleNamespace(device='cpu',scene={'feet_ground_contact':SimpleNamespace(data=data)})
    trace=Trace(env,[0],[1,0]);trace.capture_substep()
    np.testing.assert_array_equal(trace.signed_force_z[0],[[-40.,-30.]])
    np.testing.assert_array_equal(trace.forces[0],[[40.,30.]])


def test_training_admission_binds_physical_evidence_and_bounded_plan(tmp_path):
    import hashlib,json
    from src.experiment_control.posture_probe import load_training_admission
    raw=tmp_path/'raw.json';raw.write_text('original measured failure\n')
    evidence={'status':'admitted_for_single_factor_training','version':'2.11',
        'reward_profile':'profile','milestones':[501,2001],'original_backend_symptom_confirmed':True,
        'contact_clock_reviewed':True,'no_local_gpu':True,'review_required_after_last_milestone':True,
        'immutable_artifacts_sha256':{str(raw):hashlib.sha256(raw.read_bytes()).hexdigest()}}
    path=tmp_path/'admission.json';path.write_text(json.dumps(evidence))
    args=dict(version='2.11',reward_profile='profile',milestones=(501,2001))
    assert load_training_admission(path,**args)==evidence
    with pytest.raises(ValueError):load_training_admission(path,**{**args,'milestones':(501,2001,5401)})
    raw.write_text('changed\n')
    with pytest.raises(ValueError,match='evidence changed'):load_training_admission(path,**args)


def test_campaign_records_behavior_failure_without_masking_or_treating_it_as_runtime_failure(tmp_path):
    import json,hashlib
    from types import SimpleNamespace
    from scripts.run_blind_locomotion_campaign import Campaign
    checkpoint=tmp_path/'model.pt';checkpoint.write_text('unchanged policy\n')
    result={'schema':'original-backend-nominal-posture-v2-onset','status':'collected',
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'nan_guard_class':'TrainingNanGuard','policy_unchanged':True,'groups':28,'num_envs':16384,
        'runs':[{} for _ in range(28)],'accepted':False,'accepted_runs':8,
        'robot_drive_solver_check':{'status':'passed'},'initial_state_check':{'status':'passed'},
        'cpu_reference_role':'physical_model_and_reset_only'}
    calls=[]
    def run(stage,command,**kwargs):
        calls.append((stage,command,kwargs));d=tmp_path/stage;d.mkdir()
        (d/'posture_quality.json').write_text(json.dumps(result))
    owner=SimpleNamespace(posture_reference={'num_envs':16384,'cpu_reference_directory':'/physical/ref'},
        state={'selected_num_envs':16384},output=tmp_path,args=SimpleNamespace(ledger=tmp_path/'ledger'),
        run=run,publish=lambda:None)
    Campaign.measure_posture(owner,501,checkpoint)
    assert '--physical-reference-only' in calls[0][1]
    assert calls[0][2]['timeout_seconds']==1200
    assert owner.state['posture_assessments']['501']['accepted'] is False
    assert owner.state['posture_assessments']['501']['accepted_runs']==8
    owner.state['selected_num_envs']=12288
    with pytest.raises(RuntimeError,match='batch differs'):Campaign.measure_posture(owner,2001,checkpoint)


def test_posture_probe_uses_only_explicitly_admitted_capacity_sizes(tmp_path):
    import json,hashlib
    from types import SimpleNamespace
    from scripts.run_blind_locomotion_campaign import Campaign
    checkpoint=tmp_path/'model.pt';checkpoint.write_text('unchanged policy')
    result={'schema':'original-backend-nominal-posture-v2-onset','status':'collected',
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'nan_guard_class':'TrainingNanGuard','policy_unchanged':True,'groups':28,'num_envs':12288,
        'runs':[{} for _ in range(28)],'accepted':False,'accepted_runs':20,
        'robot_drive_solver_check':{'status':'passed'},'initial_state_check':{'status':'passed'},
        'cpu_reference_role':'physical_model_and_reset_only'}
    def run(stage,command,**kwargs):
        assert command[command.index('--num-envs')+1]=='12288'
        d=tmp_path/stage;d.mkdir();(d/'posture_quality.json').write_text(json.dumps(result))
    owner=SimpleNamespace(posture_reference={'num_envs':16384,'admitted_num_envs':[12288,16384],
        'cpu_reference_directory':'/physical/ref'},state={'selected_num_envs':12288},output=tmp_path,
        args=SimpleNamespace(ledger=tmp_path/'ledger'),run=run,publish=lambda:None)
    Campaign.measure_posture(owner,501,checkpoint)
    assert owner.state['posture_assessments']['501']['accepted_runs']==20
    owner.state['selected_num_envs']=24576
    with pytest.raises(RuntimeError,match='batch differs'):Campaign.measure_posture(owner,2001,checkpoint)


@pytest.mark.parametrize('batch_admission', [{'admitted_num_envs': [16384]}, {'num_envs': 16384}])
def test_nominal_assessment_accepts_the_declared_batch_without_undeclared_fields(tmp_path, batch_admission):
    from types import SimpleNamespace
    from scripts.run_blind_locomotion_campaign import Campaign

    class WorkerReached(Exception):
        pass

    def inspect_call(stage, argv, **kwargs):
        assert stage == 'posture_19001'
        assert argv[argv.index('--num-envs') + 1] == '16384'
        assert '--physical-reference-only' in argv
        assert kwargs == {'timeout_seconds': 1200}
        raise WorkerReached

    caller = SimpleNamespace(
        posture_reference=dict(cpu_reference_directory=str(tmp_path), **batch_admission),
        state={'selected_num_envs': 16384}, output=tmp_path,
        args=SimpleNamespace(ledger=tmp_path/'ledger.json'), run=inspect_call,
    )
    with pytest.raises(WorkerReached):
        Campaign.measure_posture(caller, 19001, tmp_path/'model_19000.pt')
    caller.state['selected_num_envs'] = 12288
    with pytest.raises(RuntimeError, match='differs from reviewed admission'):
        Campaign.measure_posture(caller, 19001, tmp_path/'model_19000.pt')
