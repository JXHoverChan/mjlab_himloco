"""CPU-only checks for the boundary probe's evidence and admission logic."""
from copy import deepcopy

import numpy as np
import pytest

from scripts.probe_him_native_solve_boundary import SCHEMA, admit_cpu, diff_arrays


def test_separate_numeric_and_byte_changes_at_solver_output():
    a={'qacc':np.zeros((2, 2), np.float32)}
    b={'qacc':np.array([[0.125, 0.0], [-0.0, 0.0]], np.float32)}
    assert diff_arrays(a, b, ['qacc']) == {'qacc': {'changed_world_ids':[0],
        'byte_changed_world_ids':[0, 1], 'max_abs_delta':0.125}}
    b['qacc'][1, 1]=np.nan
    with pytest.raises(ValueError, match='Invalid qacc output'):
        diff_arrays(a, b, ['qacc'])


def receipt():
    case={'condition':'slope','worlds':8,'physics_sha256':'m','input_state_sha256':'s'}
    record={'input_array_changes_from_first_assembly':[]}
    row=dict(case,verified_input_state_sha256='s',stock_matches_partition_bitwise=True,
             executed_graphs=False,native_arrays_verified=120,
             records={'reassemble':[deepcopy(record)],'fixed_assembly':[deepcopy(record)]})
    return dict(cases={'cpu':[case]},forks_per_arm=1), dict(schema=SCHEMA,status='complete',device='cpu',
        plan_sha256='p',policy_loaded=False,scored_trials=0,cases=[row])


def test_gating_requires_stock_equivalence_and_all_fixed_forks():
    plan, verified=receipt()
    admit_cpu(plan, verified, 'p')
    v=deepcopy(verified)
    v['cases'][0]['stock_matches_partition_bitwise']=False
    with pytest.raises(ValueError, match='split/stock equivalence'):
        admit_cpu(plan,v,'p')
    v=deepcopy(verified)
    v['cases'][0]['records']['fixed_assembly'][0]['input_array_changes_from_first_assembly']=['efc.J']
    with pytest.raises(ValueError, match='changed CPU input'):
        admit_cpu(plan,v,'p')
    v=deepcopy(verified)
    v['cases'][0]['records']['fixed_assembly'].clear()
    with pytest.raises(ValueError, match='Incomplete'):
        admit_cpu(plan,v,'p')
