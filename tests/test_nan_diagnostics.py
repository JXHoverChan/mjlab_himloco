"""Exercise real Warp buffers and failure boundaries without training a policy."""
from pathlib import Path
from types import SimpleNamespace
import json

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import torch
import warp as wp

from mjlab.sim.sim_data import WarpBridge
from mjlab.utils.nan_guard import NanGuardCfg
from src.nan_diagnostics import NanDiagnosticError, TrainingNanGuard, _warp_tensor, install_nan_diagnostics


@pytest.fixture(params=["cpu", "cuda:0"])
def environment(tmp_path, request):
  device=request.param
  if device.startswith("cuda") and not torch.cuda.is_available():
    pytest.skip("CUDA unavailable")
  model = mujoco.MjModel.from_xml_string('''
    <mujoco><option timestep="0.005"/><worldbody>
      <geom name="ground" type="plane" size="2 2 .1"/>
      <body name="robot" pos="0 0 .3"><freejoint/><geom type="box" size=".1 .1 .1"/>
        <site name="imu"/>
        <body pos="0 0 -.1"><joint name="knee"/>
          <geom name="leg" type="capsule" size=".02 .1"/>
        </body>
      </body></worldbody><actuator><motor joint="knee"/></actuator>
      <sensor><gyro site="imu"/></sensor>
    </mujoco>''')
  wp.init()
  with wp.ScopedDevice(device):
    wm = mjw.put_model(model, batch_sizes={'body_mass': 2})
    wd = mjw.put_data(model, mujoco.MjData(model), nworld=2, nconmax=4, njmax=8)
  config = NanGuardCfg(enabled=True, buffer_size=3, max_envs_to_dump=1, output_dir=str(tmp_path/'nan'))
  bridge = WarpBridge(wd)
  action = torch.zeros(2, 1, device=device)
  term = SimpleNamespace(raw_actions=action, processed_actions=action+0.25)
  manager = SimpleNamespace(action=action, prev_action=action.clone(), active_terms=['joint_pos'], get_term=lambda _: term)
  sim = SimpleNamespace(mj_model=model, wp_model=wm, wp_data=wd, data=bridge,
    wp_device=wp.get_device(device), use_cuda_graph=False, expanded_fields={'body_mass'})
  env = SimpleNamespace(num_envs=2, device=device, physics_dt=.005, cfg=SimpleNamespace(sim=SimpleNamespace(nan_guard=config),decimation=4),
    sim=sim, action_manager=manager, command_manager=SimpleNamespace(active_terms=['twist'], get_command=lambda _:torch.zeros(2,3,device=device)),
    scene=SimpleNamespace(terrain=None,entities={}), episode_length_buf=torch.tensor([4,7],device=device), common_step_counter=11, _sim_step_counter=1)
  return env


def make_guard(env, tmp_path):
  return TrainingNanGuard(env, task_id='fixture', log_dir=tmp_path/'train')


def test_finite_boundary_preserves_live_state_and_history(environment, tmp_path):
  guard = make_guard(environment, tmp_path)
  before = {name:_warp_tensor(getattr(environment.sim.wp_data,name)).clone()
            for name in ('qpos','qvel','ctrl','qacc_warmstart')}
  with guard.watch(environment.sim.data):
    pass
  assert guard.step_counter == 1 and len(guard.buffer) == 1
  for name,value in before.items():
    torch.testing.assert_close(_warp_tensor(getattr(environment.sim.wp_data,name)),value,rtol=0,atol=0)
  assert not list((tmp_path/'nan').glob('failure_*'))


def test_post_failure_saves_original_inputs_live_contacts_and_randomized_parameters(environment, tmp_path):
  guard = make_guard(environment, tmp_path)
  data, model = environment.sim.wp_data, environment.sim.wp_model
  _warp_tensor(data.ctrl)[1,0] = .7
  _warp_tensor(data.qacc_warmstart)[1,0] = .125
  _warp_tensor(model.body_mass)[1,1] = 12.5
  obs = {'actor':torch.arange(8,dtype=torch.float32,device=environment.device).reshape(2,4)}
  runner = SimpleNamespace(current_learning_iteration=8,alg=SimpleNamespace(
    transition=SimpleNamespace(actions=torch.tensor([[.1],[.2]],device=environment.device),observations=obs),
    save=lambda:{'actor_state_dict':{'weight':torch.ones(1)}}))
  guard.bind_runner(runner)
  contact = data.contact
  _warp_tensor(data.nacon)[0] = 2
  _warp_tensor(contact.worldid)[:2] = torch.tensor([0,1])
  _warp_tensor(contact.geom)[:2] = torch.tensor([[0,1],[0,2]])
  _warp_tensor(contact.dist)[:2] = torch.tensor([-.01,-.03])
  _warp_tensor(contact.pos)[:2] = torch.tensor([[1.,2.,3.],[4.,5.,6.]])
  with pytest.raises(NanDiagnosticError, match='post_step'):
    with guard.watch(environment.sim.data):
      _warp_tensor(data.qacc)[1,2] = float('nan')
      _warp_tensor(data.qacc_warmstart)[1,0] = float('nan')
      _warp_tensor(data.ctrl)[1,0] = .9
  directory = guard.failure_dir
  summary = json.loads((directory/'summary.json').read_text())
  assert summary['capture_complete'] is True
  assert summary['phase'] == 'post_step' and summary['nan_env_ids'] == [1]
  assert summary['nonfinite']['qacc'][0]['indices'] == [[2]]
  assert summary['contacts']['dumped_contact_count'] == 1
  assert summary['capacity']['peak_nacon_observed'] == 2
  assert summary['runner_current_learning_iteration_attribute'] == 8
  with np.load(directory/'pre_step.npz') as pre, np.load(directory/'post_step.npz') as post:
    assert pre['ctrl'][0,0] == pytest.approx(.7)
    assert pre['qacc_warmstart'][0,0] == pytest.approx(.125)
    assert np.isnan(post['qacc'][0,2]) and np.isnan(post['qacc_warmstart'][0,0])
    assert post['ctrl'][0,0] == pytest.approx(.9)
  with np.load(directory/'runtime_model.npz') as saved:
    assert saved['body_mass'].shape == (1,3)
    assert saved['body_mass'][0,1] == pytest.approx(12.5)
    # A global array is retained even when its first dimension equals nworld.
    assert saved['jnt_type'].shape == (2,)
  with np.load(directory/'contacts.npz') as saved:
    assert saved['worldid'].tolist() == [1]
    np.testing.assert_array_equal(saved['pos'],[[4.,5.,6.]])
  with np.load(directory/'nan_dump.npz',allow_pickle=True) as history:
    meta=history['_metadata'].item()
    assert meta['model_file']=='model.mjb' and meta['dumped_env_ids']==[1]
    assert history['states_step_000000'].shape == (1,model.nq+model.nv)
    assert np.isfinite(history['states_step_000000']).all()
  with np.load(directory/'policy_observations.npz') as saved:
    np.testing.assert_array_equal(saved['actor'],obs['actor'][[1]].cpu().numpy())
  state=torch.load(directory/'algorithm_at_failure.pt',weights_only=False)
  assert state['diagnostic_only'] is True
  assert (directory/'model.mjb').is_file()
  with pytest.raises(NanDiagnosticError, match='cannot continue'):
    with guard.watch(environment.sim.data):
      pytest.fail('A captured failure must never execute another physics step')


def test_nonfinite_action_stops_before_physics(environment, tmp_path):
  guard = make_guard(environment,tmp_path)
  environment.action_manager.action[1,0] = float('inf')
  with pytest.raises(NanDiagnosticError,match='pre_step'):
    with guard.watch(environment.sim.data):
      pytest.fail('Invalid input must be captured before the physics step')
  summary=json.loads((guard.failure_dir/'summary.json').read_text())
  assert summary['phase']=='pre_step'
  assert summary['first_reported_field']=='action_manager.action'
  assert summary['nonfinite']['action_manager.action'][0]['indices']==[[0]]


def test_install_is_explicit_and_disabled_guard_does_not_create_files(environment,tmp_path):
  environment.cfg.sim.nan_guard.enabled=False
  assert install_nan_diagnostics(environment,task_id='fixture',log_dir=tmp_path) is None
  assert not (tmp_path/'nan').exists()
  environment.cfg.sim.nan_guard.enabled=True
  guard=install_nan_diagnostics(environment,task_id='fixture',log_dir=tmp_path)
  assert environment.sim.nan_guard is guard


def test_sensor_only_failure_is_identified_without_claiming_position_failure(environment,tmp_path):
  guard=make_guard(environment,tmp_path)
  with pytest.raises(NanDiagnosticError,match='post_step'):
    with guard.watch(environment.sim.data):
      _warp_tensor(environment.sim.wp_data.sensordata)[1,0]=float('nan')
  summary=json.loads((guard.failure_dir/'summary.json').read_text())
  assert summary['first_reported_field']=='sensordata'
  assert set(summary['nonfinite_field_env_ids'])=={'sensordata'}
  with np.load(guard.failure_dir/'post_step.npz') as saved:
    assert np.isfinite(saved['qpos']).all() and np.isfinite(saved['qvel']).all()


def test_all_bad_env_ids_and_capacity_evidence_survive_dump_limit(environment,tmp_path):
  guard=make_guard(environment,tmp_path)
  data=environment.sim.wp_data
  with pytest.raises(NanDiagnosticError,match='post_step'):
    with guard.watch(environment.sim.data):
      _warp_tensor(data.qacc)[:,0]=float('nan')
      _warp_tensor(data.nefc)[1]=data.njmax+1
      _warp_tensor(data.overflow)[1]=1
  summary=json.loads((guard.failure_dir/'summary.json').read_text())
  assert summary['nan_env_ids']==[0,1] and summary['dumped_env_ids']==[0]
  assert summary['capacity']['nefc_exceeds_allocation_envs']==[1]
  assert summary['capacity']['overflow_seen_envs']==[1]
  with np.load(guard.failure_dir/'nan_dump.npz',allow_pickle=True) as saved:
    assert saved['_metadata'].item()['nan_env_ids']==[0,1]
  pointer=json.loads((tmp_path/'nan/nan_failure_latest_rank0.json').read_text())
  assert Path(pointer['failure_dir'])==guard.failure_dir.resolve()


def test_native_mujoco_bad_state_is_captured_even_when_finite(environment, tmp_path):
  """Finite is not sufficient: match MuJoCo's own mju_isBad magnitude limit."""
  guard = make_guard(environment, tmp_path)
  data = environment.sim.wp_data
  limit = torch.tensor(mujoco.mjMAXVAL, dtype=torch.float32, device=environment.device)
  excessive = torch.nextafter(limit, torch.full_like(limit, float('inf')))
  assert mujoco.mju_isBad(float(excessive))
  with pytest.raises(NanDiagnosticError, match='post_step'):
    with guard.watch(environment.sim.data):
      _warp_tensor(data.qacc)[1, 2] = excessive
  summary = json.loads((guard.failure_dir/'summary.json').read_text())
  assert summary['failure_kinds'] == ['mujoco_bad_state']
  assert summary['failure_env_ids'] == [1]
  assert summary['nonfinite_field_env_ids'] == {}
  assert summary['mujoco_bad_state_field_env_ids'] == {'qacc': [1]}
  assert summary['mujoco_bad_state']['qacc'][0]['indices'] == [[2]]
  with np.load(guard.failure_dir/'post_step.npz') as saved:
    assert np.isfinite(saved['qacc']).all()
    assert saved['qacc'][0, 2] == float(excessive)
  assert _warp_tensor(data.qacc)[1, 2] == excessive  # Capture never clips/resets.


def test_bad_velocity_input_aborts_before_physics_without_changing_it(environment, tmp_path):
  guard = make_guard(environment, tmp_path)
  velocity = _warp_tensor(environment.sim.wp_data.qvel)
  velocity[1, 0] = -2 * mujoco.mjMAXVAL
  with pytest.raises(NanDiagnosticError, match='pre_step'):
    with guard.watch(environment.sim.data):
      pytest.fail('Native-invalid finite input must not execute a physics step')
  summary = json.loads((guard.failure_dir/'summary.json').read_text())
  assert summary['first_reported_field'] == 'qvel'
  assert summary['mujoco_bad_state_field_env_ids'] == {'qvel': [1]}
  assert velocity[1, 0] == -2 * mujoco.mjMAXVAL


def test_native_bad_state_mask_matches_mujoco_at_the_exact_boundary():
  from src.nan_diagnostics import _mujoco_bad_state_masks
  limit = torch.tensor(mujoco.mjMAXVAL, dtype=torch.float32)
  above = torch.nextafter(limit, torch.tensor(float('inf')))
  values = torch.tensor([0., float(limit), float(above), -float(limit), -float(above),
                         float('nan'), float('inf'), -float('inf')]).reshape(-1, 1)
  mask = _mujoco_bad_state_masks({'qpos': values}, len(values))['qpos']
  expected = torch.tensor([bool(mujoco.mju_isBad(float(v))) and bool(torch.isfinite(v))
                           for v in values[:, 0]])
  assert torch.equal(mask, expected)
  # The native magnitude check is for integration state, not a guessed bound on
  # arbitrary sensor/force units. Existing nonfinite checks still cover them.
  assert _mujoco_bad_state_masks({'sensordata': values}, len(values)) == {}
