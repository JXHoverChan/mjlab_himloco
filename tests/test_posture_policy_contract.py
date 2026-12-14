"""Replay the 2.15 posture entry failure without running a local simulation."""
from copy import deepcopy
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch


class ReachedEnvironment(Exception):
    """The entry contract passed; the test stops before environment creation."""


def run_worker_to_environment(monkeypatch, tmp_path, *, clip=100.0,
                              saved_clip=100.0, physical_only=True,
                              history=5, reference_clip=None):
    import scripts.diagnose_flat_posture as worker
    import src.experiment_control.server_runtime as server
    import src.mujoco_warp_runtime as runtime
    import scripts.run_lp_acrl_cycle as cycle
    try:
        import sim2sim.snapshot as snapshot
    except ModuleNotFoundError:
        import src.snapshot as snapshot
    import src.benchmarks.blind_loco.policy as policy
    import mjlab.envs
    import mjlab.utils.os
    import mjlab.utils.torch
    import mujoco

    root=tmp_path/'cpu_reference'; cpu=root/'native_posture_16001'
    bundle=root/'diagnostic_bundle_16001'; cpu.mkdir(parents=True); bundle.mkdir()
    checkpoint=tmp_path/'model_12000.pt'; checkpoint.write_bytes(b'unchanged weights')
    model=cpu/'model.mjb'; model.write_bytes(b'physical reference; never opened as a simulator')
    (cpu/'manifest.json').write_text(json.dumps({'status':'passed',
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'bundle':str(bundle)}))
    (cpu/'SHA256.json').write_text(json.dumps({'model.mjb':hashlib.sha256(model.read_bytes()).hexdigest()}))
    (bundle/'manifest.json').write_text(json.dumps({'control':{'action_scale':{'joint':.25},
        'action_clip':reference_clip,'decimation':4,'physics_dt':.005}}))
    cfg=SimpleNamespace(actions={'joint_pos':SimpleNamespace(scale=.25)},
        decimation=4,sim=SimpleNamespace(mujoco=SimpleNamespace(timestep=.005)))
    saved={'observations':{'actor':{'history_length':5}}}
    agent={'clip_actions':saved_clip}
    monkeypatch.setattr(snapshot,'read_snapshot',lambda p: deepcopy(agent if p.name=='agent.yaml' else saved))
    monkeypatch.setattr(server,'require_server_workspace',lambda *_:None)
    monkeypatch.setattr(server,'require_supervised_job',lambda *a,**k:{'campaign':str(tmp_path)})
    monkeypatch.setattr(runtime,'configure_runtime',lambda:None)
    monkeypatch.setattr(runtime,'write_runtime_provenance',lambda *a,**k:{})
    monkeypatch.setattr(cycle,'validate_runtime_provenance',lambda *_:None)
    monkeypatch.setattr(worker,'configuration',lambda *a:cfg)
    monkeypatch.setattr(mjlab.utils.torch,'configure_torch_backends',lambda:None)
    monkeypatch.setattr(mjlab.utils.os,'dump_yaml',lambda *a:None)
    monkeypatch.setattr(mujoco,'MjModel',SimpleNamespace(from_binary_path=lambda _:object()))
    monkeypatch.setattr(policy,'load_policy',lambda *a:(torch.nn.Linear(1,1),history,{'clip_actions':clip}))
    def no_environment(*a,**k):
        raise ReachedEnvironment('No local environment or GPU was created')
    monkeypatch.setattr(mjlab.envs,'ManagerBasedRlEnv',no_environment)
    argv=['diagnose_flat_posture','--checkpoint',str(checkpoint),'--cpu-reference',str(root),
        '--output-dir',str(tmp_path/'posture'),'--ledger',str(tmp_path/'ledger'),
        '--stage','posture','--num-envs','28']
    if physical_only:argv+=['--physical-reference-only']
    monkeypatch.setattr(sys,'argv',argv)
    worker.main()


def test_physical_reference_does_not_impose_old_unclipped_policy(monkeypatch,tmp_path):
    # Exact 2.15 seam: saved policy clipping=100, old CPU reference clipping=None.
    with pytest.raises(ReachedEnvironment):
        run_worker_to_environment(monkeypatch,tmp_path)
    assert not torch.cuda.is_initialized()


def test_same_policy_reference_still_requires_matching_action_interface(monkeypatch,tmp_path):
    with pytest.raises(ValueError,match='[Cc]lip|[Pp]olicy|[Aa]ction'):
        run_worker_to_environment(monkeypatch,tmp_path,physical_only=False)


@pytest.mark.parametrize('changes',[
    {'clip':None}, {'clip':1.0}, {'history':6},
    {'clip':float('nan'),'saved_clip':float('nan')},
    {'clip':float('inf'),'saved_clip':float('inf')},
    {'clip':0.0,'saved_clip':0.0}, {'clip':True,'saved_clip':True},
])
def test_invalid_or_mismatched_checkpoint_interface_rejected_before_environment(monkeypatch,tmp_path,changes):
    with pytest.raises(ValueError):
        run_worker_to_environment(monkeypatch,tmp_path,**changes)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('clip',[None,100.0])
def test_saved_interface_preserves_raw_actions_and_clips_before_environment(clip):
    from scripts.diagnose_flat_posture import apply_checkpoint_action_interface
    raw=torch.tensor([[-117.3,-.5,.5,117.3]])
    before=raw.clone()
    applied=apply_checkpoint_action_interface(raw,clip)
    torch.testing.assert_close(raw,before)
    torch.testing.assert_close(applied,raw if clip is None else torch.tensor([[-100.,-.5,.5,100.]]))


@pytest.mark.parametrize('bad',[float('inf'),-float('inf'),float('nan')])
def test_action_interface_never_hides_nonfinite_output(bad):
    from scripts.diagnose_flat_posture import apply_checkpoint_action_interface
    raw=torch.tensor([[bad]])
    with pytest.raises(FloatingPointError,match='nonfinite'):
        apply_checkpoint_action_interface(raw,100.0)


def test_original_unclipped_same_policy_mode_is_unchanged(monkeypatch,tmp_path):
    with pytest.raises(ReachedEnvironment):
        run_worker_to_environment(monkeypatch,tmp_path,clip=None,saved_clip=None,physical_only=False)
