"""Explicit server-only resource boundary for autonomous locomotion experiments."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket

SERVER_PARENT = Path('/XYFS02/HDD_POOL/sysu_pww/sysu_pww_2/jxchen')
SERVER_REPOSITORY = SERVER_PARENT / 'himloco'
GPU_LOCK = SERVER_REPOSITORY / 'artifacts/experiment/.lp_acrl_cycle_gpu0.lock'


def cumulative_gpu_limit_seconds(contract):
    """An explicit null lifts the cumulative cap, not accounting or job limits."""
    limit = contract['limits']['server_gpu_hours']
    if limit is None:
        return None
    if type(limit) not in (int, float) or not math.isfinite(limit * 3600) or limit <= 0:
        raise ValueError('Invalid cumulative GPU limit')
    return limit * 3600



def candidate_capacity_available(candidate_count, candidate_limit, *, additional=1):
    """Explicit null removes the quantity cap, never history or admission checks.

    ``additional=0`` validates an already recorded population; the default
    reserves capacity for exactly one new configuration. Missing contract keys
    must still be rejected by the caller rather than interpreted as null.
    """
    if (type(candidate_count) is not int or candidate_count < 0
            or type(additional) is not int or additional < 0):
        raise ValueError('Invalid candidate count or requested increment')
    if candidate_limit is None:
        return True
    if type(candidate_limit) is not int or candidate_limit <= 0:
        raise ValueError('Invalid candidate limit; require a positive integer or explicit null')
    return candidate_count + additional <= candidate_limit


def validate_gpu_ledger_binding(ledger, contract, contract_sha256):
    limit = cumulative_gpu_limit_seconds(contract)
    if ledger['contract_sha256'] != contract_sha256 or ledger['limit_gpu_seconds'] != limit:
        raise RuntimeError('GPU ledger differs from the active goal contract')
    total = ledger['consumed_gpu_seconds']
    if type(total) not in (int, float) or not math.isfinite(total) or total < 0:
        raise ValueError('Invalid settled GPU time')
    return limit


def require_server_workspace(root, *, hostname=None):
    root = Path(root).resolve()
    host = socket.gethostname() if hostname is None else hostname
    versioned = root.parent == SERVER_PARENT / 'himloco_versions' and re.fullmatch(r'(?:[2-9]|[1-9]\d+)\.\d+', root.name)
    if not (root == SERVER_REPOSITORY or versioned):
        raise RuntimeError('GPU experiments require the explicit server repository or an isolated versioned server checkout; local GPU is prohibited')
    if not (host == 'runner-29155727' or host.startswith('runner-29155727-')):
        raise RuntimeError(f'Unapproved GPU host: {host}')
    return root


def require_supervised_job(ledger_path, stage, *, root, required_files, parent_pid=None):
    """Admit only a frozen worker of the parent that owns the GPU reservation."""
    root, ledger_path = Path(root).resolve(), Path(ledger_path).resolve()
    parent_pid = os.getppid() if parent_pid is None else parent_pid
    ledger = json.loads(ledger_path.read_text())
    contract_bytes = (ledger_path.parent/'goal_contract.json').read_bytes()
    contract = json.loads(contract_bytes)
    limit = validate_gpu_ledger_binding(ledger, contract, hashlib.sha256(contract_bytes).hexdigest())
    if limit is not None and ledger['consumed_gpu_seconds'] >= limit:
        raise RuntimeError('Server GPU budget is exhausted')
    jobs = [job for job in ledger['jobs'] if job['status'] == 'running']
    if len(jobs) != 1 or jobs[0]['pid'] != parent_pid or jobs[0]['name'] != stage:
        raise RuntimeError('A matching live supervising GPU job is required')
    campaign = Path(jobs[0]['campaign'])
    fingerprints = json.loads((campaign/'source_hashes.json').read_text())
    if not required_files or not set(required_files) <= fingerprints.keys():
        raise RuntimeError('Diagnostic collector must be frozen by the supervising campaign')
    for name, expected in fingerprints.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid frozen diagnostic source path: ' + name)
        if hashlib.sha256((root/relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Frozen diagnostic source differs: ' + name)
    return {'campaign': str(campaign), 'stage': stage, 'supervisor_pid': parent_pid,
            'ledger': str(ledger_path), 'contract_sha256': ledger['contract_sha256'],
            'frozen_source_files_checked': len(fingerprints)}
