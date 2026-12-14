"""Explicit reuse of successful pretraining evidence after a control-only repair.

No training retry is inferred from a failure. The caller must request this path;
all numerical/physical sources, archived identities and passed gates must match.
The failed CPU checkpoint validation is always rerun with the repaired contract.
"""
from pathlib import Path
import hashlib
import json

CONTROL_FILES = {'scripts/run_blind_locomotion_campaign.py', 'scripts/run_lp_acrl_cycle.py'}
THIS_MODULE = 'src/experiment_control/preflight_reuse.py'
RECIPE_VERSION = 'src/experiment_control/him_interface_recipe.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_completed_preflight(root, previous, checkpoint, *, source_files, seed,
                               env_counts, version, contract_sha256):
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance
    root, previous = Path(root).resolve(), Path(previous).resolve()
    read = lambda p: json.loads(Path(p).read_text())
    state, plan = read(previous/'state.json'), read(previous/'plan.json')
    required = ['geometry_proof', 'precision_contract', 'policy_chain_probe',
                *[f'capacity_{n}' for n in env_counts], 'initial_state_admission']
    if (state['status'] != 'failed' or state['stage'] != 'initial_checkpoint_validation'
            or state['completed_updates'] != 0 or state.get('startup_verified')
            or state['seed'] != seed
            or plan['contract_sha256'] != contract_sha256 or plan['capacity_cases'] != list(env_counts)
            or any(state['exit_codes'].get(k) != 0 for k in required)
            or state['exit_codes'].get('initial_checkpoint_validation') != 1
            or list(previous.glob('train_*'))):
        raise ValueError('Reuse requires reviewed, fully passed pretraining gates and a CPU validation failure')
    artifacts = {}
    def bind(path):
        path = Path(path).resolve(); artifacts[str(path)] = sha(path)
        return path
    hashes = read(previous/'source_hashes.json')
    current_names = {str(Path(p).resolve().relative_to(root)) for p in source_files}
    if set(hashes) - current_names or current_names - set(hashes) - {THIS_MODULE}:
        raise ValueError('Source closure added or removed numerical/physical code')
    changed = []
    for name, digest in hashes.items():
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe source provenance path')
        old = bind(previous/'source_at_launch'/name)
        if sha(old) != digest:
            raise ValueError('Archived source changed: ' + name)
        if sha(root/name) != digest:
            if name == RECIPE_VERSION:
                old_text = old.read_text()
                expected = old_text.replace(f"VERSION = {state['version']!r}", f"VERSION = {version!r}")
                if expected == old_text or (root/name).read_text() != expected:
                    raise ValueError('Training recipe changed beyond its version label')
            elif name not in CONTROL_FILES:
                raise ValueError('Numerical/physical training source changed: ' + name)
            changed.append(name)
    if state['version'] != version and RECIPE_VERSION not in changed:
        raise ValueError('Declared version differs without a verified label-only edit')
    bind(previous/'state.json'); bind(previous/'plan.json'); bind(previous/'source_hashes.json')
    for mode in ('precision_contract', 'policy_chain_probe', *[f'capacity_{n}' for n in env_counts]):
        result = read(previous/mode/'result.json')
        if result['status'] != 'passed':
            raise ValueError('Incomplete preflight evidence: ' + mode)
        validate_runtime_provenance(read(previous/mode/'runtime.json'))
        command_path = bind(previous/(mode+'.command.json'))
        command = read(command_path)['argv']
        expected_count = int(mode.removeprefix('capacity_')) if mode.startswith('capacity_') else 12288
        if result['num_envs'] != expected_count or command[command.index('--num-envs')+1] != str(expected_count):
            raise ValueError('Preflight environment count differs: ' + mode)
        if mode == 'policy_chain_probe' and (
                result['checkpoint_sha256'] != sha(checkpoint)
                or not result['policy_parameters_and_normalizers_unchanged']
                or result['previous_action_history_max_error'] != 0
                or result['counted_states'] != 12288*240):
            raise ValueError('Policy-chain checkpoint or history evidence differs')
        if mode.startswith('capacity_') and (
                result['seed'] != seed or not result['all_sensors_and_diagnostics']
                or result['rollout_steps'] != 24 or result['optimizer_epochs'] != 5
                or result['minibatches'] != 8 or len(result['updates']) != 5):
            raise ValueError('Complete-update capacity recipe differs')
        for path in (previous/mode).iterdir():
            if path.is_file(): bind(path)
    admission = read(previous/'admission/result.json')
    chosen = read(previous/'capacity_selection.json')['chosen_num_envs']
    if (admission['status'] != 'passed' or admission['num_envs'] != chosen
            or not admission['terminate_body_ground_contact']
            or admission['body_ground_failed_episodes'] <= 0 or admission['body_ground_nonfailures'] != 0):
        raise ValueError('Initial-state or live failure admission differs')
    validate_runtime_provenance(read(previous/'admission/runtime.json'))
    for path in (previous/'admission').iterdir():
        if path.is_file(): bind(path)
    for path in (previous/'initial_state_admission.command.json', previous/'capacity_selection.json', checkpoint):
        bind(path)
    return {'status': 'passed', 'previous': str(previous),
            'source_files_verified': len(hashes), 'changed_control_files': changed,
            'added_control_module': THIS_MODULE if THIS_MODULE not in hashes else None,
            'reused_stages': required, 'fresh_checkpoint_validation_required': True,
            'capacities': [read(previous/f'capacity_{n}/result.json') for n in env_counts],
            'admission_directory': str(previous/'admission'),
            'immutable_artifacts_sha256': artifacts}
