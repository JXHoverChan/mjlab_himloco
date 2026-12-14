"""Native CPU single-joint fixture; never a policy rollout or a GPU job."""
import mujoco
import numpy as np
import pytest

from src.experiment_control.him_actuation_audit import PositionDrive, audit_actuation


def model(extra='', integrator='implicitfast'):
    return mujoco.MjModel.from_xml_string(f'''
      <mujoco><compiler angle="radian"/>
        <option gravity="0 0 0" integrator="{integrator}"/>
        <worldbody><body>
          <joint name="hinge" type="hinge" range="-1 1"/>
          <geom type="sphere" size=".1" mass="1"/>
        </body></worldbody>
        <actuator><position joint="hinge" kp="20" kv="1" forcerange="-3 3" {extra}/></actuator>
      </mujoco>''')


def solve(m, q, target, velocity=0.):
    d = mujoco.MjData(m)
    d.qpos[0], d.qvel[0], d.ctrl[0] = q, velocity, target
    mujoco.mj_step(m, d)
    return [getattr(d, name).copy() for name in (
        'ctrl', 'actuator_length', 'actuator_velocity', 'actuator_force', 'qfrc_actuator')], d.qpos.copy()


def test_target_travel_and_force_limit_are_different_native_events():
    m = model()
    a, integrated = solve(m, .99, 1.01)
    b, _ = solve(m, 0., .7)
    assert integrated[0] != a[1][0]  # force came from the solved pre-integration geometry
    s = audit_actuation(PositionDrive.from_model(m), *map(np.stack, zip(a, b)))
    assert s.target_outside_travel[:, 0].tolist() == [True, False]
    assert s.native_at_force_bound[:, 0].tolist() == [False, True]
    assert s.confirmed_force_clip[:, 0].tolist() == [False, True]
    np.testing.assert_allclose(s.unlimited_force[:, 0], [.4, 14.])


def test_control_limit_is_applied_before_force_and_exact_contact_is_not_proof_of_clipping():
    m = model('ctrlrange="-.15 .15"')
    sample, _ = solve(m, 0., 2.)
    s = audit_actuation(PositionDrive.from_model(m), *sample)
    assert s.target_outside_travel.item()
    assert s.native_at_force_bound.item()
    assert not s.confirmed_force_clip.item()
    assert s.force_boundary_unresolved.item()
    assert s.unlimited_force.item() == 3.


def test_post_integration_state_cannot_be_used_to_explain_last_solved_force():
    m = model()
    a, integrated = solve(m, .0, .1, 1.)
    # Legitimate data pass, even in the native float32 storage precision.
    audit_actuation(PositionDrive.from_model(m), *(x.astype(np.float32) for x in a))
    a[1] = integrated
    with pytest.raises(ValueError, match='does not reproduce native actuator force'):
        audit_actuation(PositionDrive.from_model(m), *a)


def test_unsupported_integrator_and_nonfinite_data_stop_the_audit():
    with pytest.raises(ValueError, match='integrator'):
        PositionDrive.from_model(model(integrator='RK4'))
    m = model()
    sample, _ = solve(m, .0, .1)
    sample[3][0] = np.nan
    with pytest.raises(ValueError, match='nonfinite'):
        audit_actuation(PositionDrive.from_model(m), *sample)


def test_substep_summary_keeps_terminal_step_and_excludes_later_resets():
    from src.experiment_control.him_actuation_audit import summarize_trace

    m = model()
    drive = PositionDrive.from_model(m)
    outside, _ = solve(m, .99, 1.01)
    clipped, _ = solve(m, 0., .7)
    frame = np.stack((np.stack(outside, axis=-1), np.stack(clipped, axis=-1)))
    samples = np.repeat(frame[None], 6, axis=0)
    # Both active for settling and first measured step. World 1 then ends;
    # its subsequent native force-at-bound values cannot be attributed to it.
    active = np.array([[True, True]] * 4 + [[True, False]] * 2)
    result = summarize_trace(drive, samples, active, decimation=2, settle_steps=1)
    assert result['measured_substeps'] == [4, 2]
    assert result['counts']['target_outside_travel'] == [[4], [0]]
    assert result['counts']['inside_and_clipped'] == [[0], [2]]
    assert result['counts']['outside_and_clipped'] == [[0], [0]]
    active[-1, 1] = True
    with pytest.raises(ValueError, match='re-entered'):
        summarize_trace(drive, samples, active, decimation=2, settle_steps=1)


def test_worker_rejects_local_launch_before_loading_any_checkpoint(tmp_path, monkeypatch):
    from scripts import capture_him_actuation
    from src.experiment_control import server_runtime

    monkeypatch.setattr(server_runtime.socket, 'gethostname', lambda: 'local-workstation')
    output = tmp_path/'must-not-exist'
    with pytest.raises(RuntimeError, match='GPU experiments require|Unapproved GPU host'):
        capture_him_actuation.main(['--checkpoint', str(tmp_path/'not-there.pt'), '--reference', str(tmp_path),
            '--output-dir', str(output), '--ledger', str(tmp_path/'ledger.json'), '--stage', 'diagnosis'])
    assert not output.exists()


def test_reference_pairing_rejects_command_or_state_identity_changes(tmp_path):
    import sqlite3
    from scripts.capture_him_actuation import IDENTITY, require_paired_trials

    database = tmp_path/'trials.sqlite'
    row = dict(zip(IDENTITY, ('slopes_combined_r2', 0, 0, 1, 'bank0', 'initial', 'command', 1.5, .5, .8)))
    with sqlite3.connect(database) as db:
        db.execute(f'CREATE TABLE trials ({",".join(IDENTITY)})')
        db.execute(f'INSERT INTO trials VALUES ({",".join("?" for _ in IDENTITY)})', tuple(row.values()))
    require_paired_trials(database, [dict(row, survival=0, failure='thigh_contact')])
    with pytest.raises(ValueError, match='frozen initial states'):
        require_paired_trials(database, [dict(row, initial_sha='different')])


def test_campaign_actuation_is_opt_in_and_uses_existing_gpu_budget_runner(tmp_path):
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from scripts.run_blind_locomotion_campaign import Campaign

    args = SimpleNamespace(output_dir=tmp_path/'campaign', seed=42, ledger=tmp_path/'gpu_ledger.json',
                           capture_actuation_at=[])
    campaign = Campaign(args)
    calls = []

    def run(stage, command, **kwargs):
        calls.append((stage, command, kwargs))
        target = campaign.output/stage
        target.mkdir(parents=True)
        (target/'manifest.json').write_text(json.dumps({'status': 'complete', 'cases': dict.fromkeys('abcd', {})}))

    campaign.run = run
    checkpoint, reference = Path('/model_16000.pt'), Path('/eval_16001_seed20261010')
    assert campaign.capture_actuation(16001, checkpoint, reference) is None
    assert not calls
    args.capture_actuation_at = [16001]
    result = campaign.capture_actuation(16001, checkpoint, reference)
    stage, argv, options = calls[0]
    assert stage == 'him_actuation_16001'
    assert argv[:4] == [sys.executable, '-u', '-m', 'scripts.capture_him_actuation']
    assert argv[argv.index('--reference')+1] == str(reference)
    assert argv[argv.index('--ledger')+1] == str(args.ledger)
    assert options == {'gpu': True, 'timeout_seconds': 900}
    assert result['no_learning'] and len(calls) == 1
