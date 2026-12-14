"""Replay one stock mjlab physics substep from an identical native state.

This separate diagnostic never loads a policy, scores trials, mutates contact
rows, or edits its frozen simulator checkout. Use the server-only supervisor
for CUDA. CPU is the executable preflight, not a substitute GPU measurement.
"""
from __future__ import annotations


import argparse
from contextlib import nullcontext
from dataclasses import fields, is_dataclass
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import sys


SCHEMA = 'him-native-complete-state-single-step-repeat-v1'
STAGE = 'native_step_gpu'
SEED = 20261010
ASSESSMENT_BATCH, CPU_WORLDS = 512, 8
SETTLE_CONTROL_STEPS, REPEATS = 20, 16
CASES = (('slopes', 'combined', 2), ('stairs', 'linear', 1))
GPU_TIMEOUT, GPU_RESERVATION, WALL_SECONDS = 300, 360, 480
# Include physical contact content, not the allocation ID or efc address.
CONTACT_CONTENT = ('geom', 'dist', 'pos', 'frame', 'includemargin', 'friction',
                   'solref', 'solreffriction', 'solimp', 'dim', 'type')
TRACE_FIELDS = ('time', 'qpos', 'qvel', 'act', 'qacc', 'qacc_warmstart', 'sensordata',
                'actuator_force', 'qfrc_smooth', 'qacc_smooth', 'qfrc_constraint')


def read(path):
    return json.loads(Path(path).read_text())


def native_arrays(value, wp):
    """Buffers in the native dataclass tree; do not replace graph-bound arrays."""
    arrays = {}

    def visit(obj, prefix):
        for field in fields(obj):
            name = f'{prefix}{field.name}'
            x = getattr(obj, field.name)
            if isinstance(x, wp.array):
                arrays[name] = x
            elif is_dataclass(x):
                visit(x, name + '.')

    visit(value, '')
    return arrays


def bytes_digest(values):
    import numpy as np

    digest = hashlib.sha256()
    for key, value in sorted(values.items()):
        a = np.ascontiguousarray(value)
        digest.update(repr((key, a.shape, a.dtype.str)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def contact_orders(trace, worlds):
    """Exact multisets and ordering *per* world, not global interleaving."""
    import numpy as np

    count = len(trace['contact.worldid'])
    pieces = []
    for key in CONTACT_CONTENT:
        arr = np.ascontiguousarray(trace['contact.' + key])
        stride_bytes = arr.dtype.itemsize * int(np.prod(arr.shape[1:]))
        pieces.append(arr.view(np.uint8).reshape(count, stride_bytes))
    records = np.ascontiguousarray(np.concatenate(pieces, axis=1))
    groups = [[] for _ in range(worlds)]
    for w, row in zip(trace['contact.worldid'], records, strict=True):
        if not 0 <= w < worlds:
            raise ValueError('Invalid contact owner')
        groups[int(w)].append(row.tobytes())
    return groups


def compare_solves(reference, current, worlds, *, reference_contacts=None):
    import numpy as np

    if reference_contacts is None:
        reference_contacts = contact_orders(reference, worlds)
    cur = contact_orders(current, worlds)
    order_only, contents = [], []
    for w, (a, b) in enumerate(zip(reference_contacts, cur, strict=True)):
        if a != b:
            (order_only if sorted(a) == sorted(b) else contents).append(w)
    by_field = {}
    for key in (*TRACE_FIELDS, 'nefc'):
        a, b = reference[key], current[key]
        if (a.shape != b.shape or a.dtype != b.dtype or len(a) != worlds
                or not (np.isfinite(a).all() and np.isfinite(b).all())):
            raise ValueError(f'Invalid paired solver field {key}')
        diff = np.abs(a.astype('float64') - b.astype('float64')).reshape(worlds, -1)
        a_bytes, b_bytes = (np.ascontiguousarray(x).view(np.uint8).reshape(worlds, -1) for x in (a, b))
        by_field[key] = {'changed_world_ids': np.flatnonzero((diff != 0).any(axis=1)).tolist(),
                         'byte_changed_world_ids': np.flatnonzero((a_bytes != b_bytes).any(axis=1)).tolist(),
                         'max_abs_delta': float(np.max(diff, initial=0.0))}
    return {'contact_order_only_world_ids': order_only, 'contact_content_changed_world_ids': contents,
            'global_contact_digest_changed': bytes_digest({k: reference['contact.'+k] for k in ('worldid', *CONTACT_CONTENT)}) !=
                                             bytes_digest({k: current['contact.'+k] for k in ('worldid', *CONTACT_CONTENT)}),
            'by_field': by_field}


def setup_plan(args, root):
    from importlib.metadata import distribution
    from scripts.run_lp_acrl_cycle import sha, validate_runtime_provenance, validate_selected_runtime

    release, decision, output = root, args.parent_state.parent, args.output_dir
    if (release.name != '4.1' or decision.name != 'diagnosis_4_1_tracking_repeatability'
            or output.parent != decision.parent or output.name != 'diagnosis_4_1_native_step_repeat'
            or sys.executable != '/opt/venv/bin/python'):
        raise ValueError('Unexpected frozen release or diagnostic scope')
    state = read(args.parent_state)
    result_path = decision / 'result.json'
    if (state['status'] != 'needs_diagnosis' or state['stage'] != 'tracking_repeatability_review'
            or state['reproducible_without_probe'] is not False or state['child_pid'] is not None
            or Path(f'/proc/{state["driver_pid"]}').exists() or state['source_root'] != str(release)
            or state['result_sha256'] != args.parent_result_sha256
            or sha(result_path) != args.parent_result_sha256):
        raise ValueError('Prior unchanged replay must be terminal and reviewed')
    check_hold(args)
    ref = Path(read(result_path)['jobs'][0]['reference'])
    if ref != decision.parent / 'campaign_4_1_mirror_pair/eval_mirror_20261010':
        raise ValueError('Unexpected reference for benchmark physics identity')
    manifest = read(ref / 'manifest.json')
    runtime = read(ref / 'runtime.json')
    validate_runtime_provenance(runtime)
    runtime_lock = validate_selected_runtime(root / 'mujoco_warp.runtime.local.json')
    if (runtime['selection']['package_root'] != runtime_lock['config']['package_root']
            or runtime['python_executable'] != sys.executable
            or any(version(p) != v for p, v in manifest['software']['packages'].items())):
        raise ValueError('Installed runtime does not match the archived benchmark')
    manifest_path = decision / 'source_hashes.json'
    source = read(manifest_path)
    expected = manifest['software']['source_sha256'] | manifest['software']['robot_asset_sha256']
    if any(source.get(p) != h for p, h in expected.items()):
        raise ValueError('Benchmark source does not match the frozen checkout')
    if any(Path(p).is_absolute() or '..' in Path(p).parts or sha(root / p) != h for p, h in source.items()):
        raise ValueError('Frozen source identity differs')
    full = [args.parent_state, result_path, manifest_path, args.contract, Path(sys.executable),
            Path(__file__).resolve(), *(ref / n for n in ('manifest.json','runtime.json','artifact_manifest.json'))]
    backend = Path(runtime['collision_convex_file']).parent
    full += [backend / (x + '.py') for x in ('collision_convex', 'collision_gjk', 'collision_hfield',
                 'collision_core', 'collision_driver', 'constraint', 'forward', 'io', 'sensor', 'solver', 'types')]
    full.append(Path(distribution('mjlab').locate_file('mjlab/sim/sim.py')))
    return {'schema': SCHEMA, 'scope': 'no policy; no score; stock mjlab single physics substep; archive only',
            'contract_sha256': sha(args.contract), 'source_root': str(root), 'output': str(output),
            'parent_state': str(args.parent_state), 'parent_result_sha256': args.parent_result_sha256,
            'source_hashes': source, 'immutable_inputs': {str(p): sha(p) for p in full},
            'physics_sha256': {k: manifest['compiled_physics'][k] for k, _, _ in CASES},
            'reference_manifest': str(ref / 'manifest.json'),
            'layout': SEED, 'cases': [list(x) for x in CASES], 'cpu_worlds': CPU_WORLDS,
            'gpu_worlds': ASSESSMENT_BATCH, 'settle_control_steps': SETTLE_CONTROL_STEPS,
            'forks_per_snapshot': REPEATS, 'gpu_timeout_seconds': GPU_TIMEOUT, 'gpu_reservation_seconds': GPU_RESERVATION}


def check_hold(args):
    from scripts.run_blind_locomotion_campaign import UserHold

    if any((p / marker).exists() for p in (args.contract.parent, args.parent_state.parent,
           args.contract.parent / 'event_driven_wait', args.output_dir)
           for marker in ('STOP', 'PAUSE', 'MANUAL_GOAL_HOLD')):
        raise UserHold('Manual hold; no simulation or restart')


def assert_capacity(data):
    import numpy as np

    n, nb = int(data.nacon.numpy().item()), int(data.ncollision.numpy().item())
    counts = data.nefc.numpy()
    overflow = data.overflow.numpy()
    record = {'contacts': n, 'broadphase_pairs': nb, 'max_constraints': int(counts.max(initial=0)),
              'contact_capacity': data.naconmax, 'constraint_capacity_per_world': data.njmax,
              'overflow_world_ids': np.flatnonzero(overflow).tolist()}
    if not (0 <= n <= data.naconmax and 0 <= nb <= data.naconmax and
            np.all((0 <= counts) & (counts <= data.njmax)) and not record['overflow_world_ids']):
        raise RuntimeError(f'Untrustworthy native buffer population: {record}')
    return record


def sample_solve(data):
    import numpy as np

    capacity = assert_capacity(data)
    # Warp returns a view of live CPU buffers. Every retained fork, including
    # the reference used after restoring the next fork, must own its values.
    traces = {k: getattr(data, k).numpy().copy() for k in (*TRACE_FIELDS, 'nefc')}
    n = capacity['contacts']
    for key in ('worldid', *CONTACT_CONTENT, 'efc_address'):
        traces['contact.' + key] = getattr(data.contact, key).numpy()[:n].copy()
    if not n or not all(np.isfinite(a).all() for a in traces.values()):
        raise RuntimeError('Require real contacts and finite post-step fields')
    if not np.all((0 <= traces['contact.worldid']) & (traces['contact.worldid'] < data.nworld)):
        raise ValueError('Contact has an invalid native world id')
    return traces, capacity


def replay_case(device, case, plan, directory):
    import mujoco
    import numpy as np
    import torch
    import warp as wp
    from mjlab.envs import ManagerBasedRlEnv
    from src.benchmarks.blind_loco.runner import compiled_physics_sha
    from src.benchmarks.him_tracking.protocol import Condition, terrain_bank, test_plan
    from src.benchmarks.him_tracking.terrains import make_environment_cfg, spawn_offsets
    from src.nan_diagnostics import INTEGRATION_FIELDS, install_nan_diagnostics
    from scripts.run_lp_acrl_cycle import sha, write_json

    kind, command_mode, scale = case
    condition = Condition(kind, command_mode, scale)
    worlds = plan['cpu_worlds'] if device == 'cpu' else plan['gpu_worlds']
    _, jitter, levels, types = test_plan(condition, ASSESSMENT_BATCH, 0, SEED)
    bank = terrain_bank(kind)
    history = read(plan['reference_manifest'])['checkpoint']['history_length']
    cfg = make_environment_cfg(bank, worlds, history, SEED)
    cfg.sim.nan_guard.enabled = True
    cfg.sim.nan_guard.output_dir = str(directory / 'nan_guard')
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        sim = env.sim
        data = sim.wp_data
        solved_model = sim.mj_model
        physics = compiled_physics_sha(solved_model)
        if (physics != plan['physics_sha256'][kind] or solved_model.nflex or solved_model.nplugin
                or solved_model.opt.integrator not in (int(mujoco.mjtIntegrator.mjINT_EULER),
                          int(mujoco.mjtIntegrator.mjINT_IMPLICIT), int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST))
                or bool(sim.use_cuda_graph and sim.step_graph is not None) != (device == 'cuda:0')):
            raise ValueError('Diagnostic must use the archived rigid scene, one solve and unchanged device step path')
        if install_nan_diagnostics(env, task_id='native no-policy single-step repeat', log_dir=directory) is None:
            raise RuntimeError('Detailed NaN diagnostics not attached')
        native_device = sim.wp_device
        with torch.inference_mode(), wp.ScopedDevice(native_device):
            term = env.command_manager.get_term('twist')
            term.schedule = torch.zeros((worlds, SETTLE_CONTROL_STEPS + 1, 3), device=device)
            term.active.fill_(True)
            terrain = env.scene.terrain
            terrain.terrain_types[:] = torch.as_tensor(types[:worlds], device=device)
            terrain.terrain_levels[:] = 0
            terrain.env_origins[:] = terrain.terrain_origins[0, terrain.terrain_types]
            env.benchmark_initial_offsets = torch.as_tensor(spawn_offsets(bank, types[:worlds], jitter[:worlds]), device=device)
            env.benchmark_initial_pitch = torch.zeros(worlds, device=device)
            env.reset(seed=SEED)
            assert_capacity(data)
            actions = torch.zeros((worlds, env.action_manager.total_action_dim), device=device)
            for _ in range(SETTLE_CONTROL_STEPS):
                env.step(actions)
                assert_capacity(data)
            if device != 'cpu':
                # Observe fully completed work across the Torch/Warp streams before snapshotting.
                torch.cuda.synchronize(device)
            native = native_arrays(data, wp)
            sources = {k: wp.clone(arr) for k, arr in native.items() if arr.size}
            scalar_fields = {field.name: getattr(data, field.name) for field in fields(data)
                             if isinstance(getattr(data, field.name), (int, float, bool))}
            input_fields = tuple(k for k in (*INTEGRATION_FIELDS, 'tree_asleep') if k in native)
            if set(INTEGRATION_FIELDS) - set(input_fields) or 'tree_asleep' not in input_fields:
                raise RuntimeError('Missing integration state in the pinned native simulator')
            state_in = {k: native[k].numpy().copy() for k in input_fields}
            input_digest = bytes_digest(state_in)
            model_arrays = native_arrays(sim.wp_model, wp)
            model_digest = bytes_digest({k: a.numpy() for k, a in model_arrays.items() if a.size})
            save = directory / 'physical_inputs.npz'
            np.savez(save, **state_in, terrain_types=types[:worlds], terrain_levels=levels[:worlds])
            reference, first_contacts = None, None
            records = []
            for index in range(REPEATS):
                if any(native_arrays(data, wp)[key] is not arr for key, arr in native.items()):
                    raise RuntimeError('A live graph-bound array was replaced')
                for k, src in sources.items():
                    wp.copy(native[k], src)
                if any(getattr(data, k) != v for k, v in scalar_fields.items()):
                    raise RuntimeError('Scalar native state changed during a replay')
                # Copy all buffers, then byte-check integration inputs independently before each fork.
                observed = bytes_digest({k: native[k].numpy() for k in input_fields})
                if observed != input_digest:
                    raise RuntimeError('Restored integration inputs differ')
                write_json(directory / 'current_fork.json', {'index': index, 'input_sha256': observed})
                sim.step()  # Same step_graph / native forward+solve+integration as the benchmark.
                measured, capacity = sample_solve(data)
                dst = directory / f'fork_{index:02d}.npz'
                np.savez(dst, **measured)
                if reference is None:
                    reference = measured
                    first_contacts = contact_orders(reference, worlds)
                diff = compare_solves(reference, measured, worlds, reference_contacts=first_contacts)
                records.append({'fork': index, 'integration_input_sha256': observed,
                                'file_sha256': sha(dst), 'capacity': capacity, **diff})
                write_json(directory / 'partial.json', records)
            if model_digest != bytes_digest({k: a.numpy() for k, a in model_arrays.items() if a.size}):
                raise RuntimeError('Physically compiled model arrays changed')
        return {'condition': condition.name, 'worlds': worlds, 'physics_sha256': physics, 'physics_dt': env.physics_dt,
                'integrator': int(solved_model.opt.integrator), 'uses_stock_cuda_graph': sim.use_cuda_graph,
                'compiled_model_array_sha256': model_digest, 'input_state_sha256': input_digest,
                'physical_inputs_archive_sha256': sha(save), 'integration_fields': list(input_fields),
                'native_saved_arrays': sorted(sources), 'num_native_saved_arrays': len(sources),
                'replays': records}
    finally:
        env.close()


def run_fixture(args, plan, device, output):
    from scripts.run_lp_acrl_cycle import sha, validate_runtime_provenance, write_json
    from src.mujoco_warp_runtime import configure_runtime, verify_runtime

    configure_runtime()
    runtime = verify_runtime()
    validate_runtime_provenance(runtime)
    import torch
    import warp as wp
    from mjlab.utils.torch import configure_torch_backends

    if device == 'cpu' and (os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_available() or wp.is_cuda_available()):
        raise RuntimeError('CPU preflight must not see a CUDA device')
    configure_torch_backends()
    output.mkdir(exist_ok=False)
    result = {'schema': SCHEMA, 'status': 'running', 'device': device, 'runtime': runtime,
              'plan_sha256': sha(args.plan), 'policy_loaded': False, 'scored_trials': 0, 'cases': []}
    write_json(output / 'result.json', result)
    try:
        for case in plan['cases']:
            check_hold(args)
            d = output / case[0]; d.mkdir()
            result['cases'].append(replay_case(device, case, plan, d))
            write_json(output / 'result.json', result)
        result['status'] = 'complete'
    except BaseException as e:
        result.update(status='failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        write_json(output / 'result.json', result)


def supervise(args, root):
    from scripts.run_blind_locomotion_campaign import BudgetExceeded, Campaign, UserHold
    from scripts.run_lp_acrl_cycle import now, sha, write_json
    from src.experiment_control.server_runtime import GPU_LOCK, candidate_capacity_available

    class DiagnosticCampaign(Campaign):
        def guard(self):
            check_hold(self.args)
            super().guard()

    with GPU_LOCK.open('a') as gpu, args.ledger.with_suffix('.lock').open('a') as ledger_lock:
        for lock in (gpu, ledger_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read_pinned_plan(args, root)
        receipt = read(args.cpu_receipt)
        if (sha(args.cpu_receipt) != args.cpu_sha256 or receipt['status'] != 'complete' or receipt['schema'] != SCHEMA
                or receipt['device'] != 'cpu' or receipt['plan_sha256'] != args.plan_sha256 or receipt['policy_loaded']
                or receipt['scored_trials'] or [r['condition'] for r in receipt['cases']] !=
                    [f'{k}_{m}_r{s}' for k, m, s in CASES]
                or any(len(r['replays']) != REPEATS or r['worlds'] != CPU_WORLDS
                       or r['physics_sha256'] != plan['physics_sha256'][k] or r['uses_stock_cuda_graph']
                       or r['num_native_saved_arrays'] == 0
                       for r, (k, _, _) in zip(receipt['cases'], CASES, strict=True))):
            raise ValueError('Successful verified CPU-only fixture required before GPU')
        args.seed, args.max_wall_hours = SEED, WALL_SECONDS / 3600
        run = DiagnosticCampaign(args)
        run.contract, run.contract_sha, run.ledger = read(args.contract), sha(args.contract), read(args.ledger)
        ledger, limits = run.ledger, run.contract['limits']
        if (ledger['contract_sha256'] != run.contract_sha or ledger['limit_gpu_seconds'] != limits['server_gpu_hours'] * 3600
                or ledger['limit_gpu_seconds'] - ledger['consumed_gpu_seconds'] < GPU_RESERVATION
                or any(j['status']=='running' for j in ledger['jobs'])
                or not candidate_capacity_available(len(ledger['candidate_configurations']), limits['major_candidate_training_configurations'])):
            raise BudgetExceeded('Original budget cannot cover this fixed diagnostic and its stop margin')
        run.fingerprints = plan['source_hashes']
        run.reused_artifacts = plan['immutable_inputs'] | {str(args.plan): args.plan_sha256,
                                                         str(args.cpu_receipt): args.cpu_sha256}
        run.guard()
        run.output.mkdir(exist_ok=False)
        run.owns_output = run.owns_ledger = True
        write_json(run.output/'plan.json', plan)
        write_json(run.output/'source_hashes.json', run.fingerprints)
        run.state.update(version='4.1', workflow='native_step_repeat', training_started=False,
            completed_updates=19001, assessment_only=True, preflight_complete=True, formal_goal_complete=False,
            parent_state=str(args.parent_state), gpu_reservation_seconds=GPU_RESERVATION)
        run.publish()
        try:
            command = [sys.executable, '-u', '-B', str(Path(__file__).resolve()), 'gpu-worker',
                '--parent-state', str(args.parent_state), '--parent-result-sha256', args.parent_result_sha256,
                '--output-dir', str(run.output), '--plan', str(args.plan), '--plan-sha256', args.plan_sha256]
            run.run(STAGE, command, timeout_seconds=GPU_TIMEOUT)
            run.guard()
            result = run.output/STAGE/'result.json'
            if read(result)['status'] != 'complete':
                raise RuntimeError('Incomplete fixture output')
            run.state.update(status='needs_diagnosis', stage='native_step_repeat_review', finished=now(),
                             result=str(result), result_sha256=sha(result))
        except BaseException as e:
            run.state.update(status='paused_user' if isinstance(e, UserHold) else 'failed',
                             stage='native_step_repeat_interrupted', error=f'{type(e).__name__}: {e}', finished=now())
            raise
        finally:
            run.stop_child()
            run.publish()


def read_pinned_plan(args, root):
    from scripts.run_lp_acrl_cycle import sha

    if sha(args.plan) != args.plan_sha256:
        raise ValueError('Plan checksum mismatch')
    plan = read(args.plan)
    if setup_plan(args, root) != plan:
        raise ValueError('Review plan or frozen input identity changed')
    return plan


def main():
    if __package__ in (None, ''):
        sys.path.insert(0, str(Path.cwd()))
    from scripts.run_blind_locomotion_campaign import ROOT
    from src.experiment_control.server_runtime import require_server_workspace, require_supervised_job

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('plan', 'cpu-fixture', 'supervise', 'gpu-worker'))
    p.add_argument('--parent-state', type=Path, required=True)
    p.add_argument('--parent-result-sha256', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--plan', type=Path)
    p.add_argument('--plan-sha256')
    p.add_argument('--cpu-receipt', type=Path)
    p.add_argument('--cpu-sha256')
    a = p.parse_args()
    a.parent_state, a.output_dir = a.parent_state.resolve(), a.output_dir.resolve()
    a.contract = a.parent_state.parent.parent/'goal_contract.json'
    a.ledger = a.contract.parent/'gpu_ledger.json'
    root = require_server_workspace(ROOT)
    if Path.cwd() != root:
        raise ValueError('Work only from the pinned server workspace')
    if a.mode == 'plan':
        print(json.dumps(setup_plan(a, root), sort_keys=True, indent=2, allow_nan=False))
        return
    if not a.plan or not a.plan_sha256:
        p.error('Fixture/supervisor needs the exact reviewed plan')
    a.plan = a.plan.resolve()
    if a.mode == 'supervise':
        if not a.cpu_receipt or not a.cpu_sha256:
            p.error('Supervisor needs the exact CPU fixture receipt')
        a.cpu_receipt = a.cpu_receipt.resolve()

        def interrupt(signum, _frame):
            raise InterruptedError(f'Supervisor received signal {signum}')

        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGINT, interrupt)
        supervise(a, root)
        return
    plan = read_pinned_plan(a, root)
    if a.mode == 'cpu-fixture':
        run_fixture(a, plan, 'cpu', a.plan.parent/'cpu_fixture')
    else:
        scope = require_supervised_job(a.ledger, STAGE, root=root, required_files=(
            'mujoco_warp.runtime.local.json', 'src/nan_diagnostics.py', 'src/benchmarks/him_tracking/runner.py'))
        if Path(scope['campaign']) != a.output_dir or os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise RuntimeError('Require the matching locked server GPU reservation')
        run_fixture(a, plan, 'cuda:0', a.output_dir/STAGE)


if __name__ == '__main__':
    main()
