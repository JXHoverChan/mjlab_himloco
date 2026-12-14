"""Exact contact comparison for a storage-layout-only physics dependency change."""
from __future__ import annotations

import numpy as np

CONTACT_FLOATS = ('dist', 'pos', 'frame', 'includemargin', 'friction', 'solref', 'solreffriction', 'solimp')
CONTACT_INTS = ('dim', 'geom', 'worldid', 'type')


def canonical_contacts(values):
    """Sort raw contact records for comparison only; never rewrite simulator state."""
    names = CONTACT_INTS + CONTACT_FLOATS
    if set(values) != set(names):
        raise ValueError('Incomplete contact result')
    n = len(values['dist'])
    if any(len(values[name]) != n for name in names):
        raise ValueError('Inconsistent contact population')
    if any(not np.isfinite(values[name]).all() for name in CONTACT_FLOATS):
        raise ValueError('Nonfinite raw contact')
    # All fields participate, including tangential frames and solver parameters.
    columns = [values[name].reshape(n, int(np.prod(values[name].shape[1:]))) for name in names]
    keys = [column[:, i] for column in columns for i in range(column.shape[1])]
    order = np.lexsort(tuple(reversed(keys))) if n else np.empty(0, dtype=int)
    return {name: np.ascontiguousarray(values[name][order]) for name in names}


def compare_contacts(original, prepared):
    left, right = map(canonical_contacts, (original, prepared))
    for name in left:
        if left[name].dtype != right[name].dtype or left[name].shape != right[name].shape:
            raise ValueError(f'Contact layout or population differs: {name}')
        if left[name].tobytes() != right[name].tobytes():
            raise ValueError(f'Contact bytes differ: {name}')
    return dict(contact_count=len(left['dist']), all_fields_bitwise_equal=True)


def assert_workspace_layout(allocations, *, persistent, executed_grid_sizes=()):
    """Reject the original capacity-sized scratch, without accepting a lower capacity."""
    if len(allocations) != 17:
        raise ValueError('Expected every EPA and multicontact scratch array')
    rows = {int(item['shape'][0]) for item in allocations}
    if len(rows) != 1:
        raise ValueError('Workspace arrays disagree on lane ownership')
    row_count=next(iter(rows))
    capacity=allocations[0]['ccd_capacity']
    if persistent:
        if (not executed_grid_sizes or any(type(x) is not int or x<=0 for x in executed_grid_sizes)
                or row_count!=max(executed_grid_sizes) or row_count>capacity):
            raise ValueError('Scratch layout differs from actual execution lanes')
    elif row_count!=capacity:
        raise ValueError('Reference scratch differs from the original CCD capacity')
    if any(item['bytes'] < 0 for item in allocations):
        raise ValueError('Invalid allocation receipt')
    return dict(rows=next(iter(rows)), bytes=sum(item['bytes'] for item in allocations))


def validate_gpu_admission(result, state, *, original_sha256, prepared_sha256):
    """A storage-layout release needs completed exact GPU evidence, not a whitelist."""
    if (state.get('status') != 'needs_diagnosis'
            or state.get('stage') != 'ccd_workspace_admitted'
            or state.get('training_started') is not False or state.get('child_pid') is not None
            or result.get('status') != 'passed'
            or result.get('original_convex_sha256') != original_sha256
            or result.get('prepared_convex_sha256') != prepared_sha256
            or result.get('unchanged_capacity_and_iterations') is not True
            or result.get('no_learning_updates') is not True
            or result.get('analytical_surface_cases_per_dependency') != [38, 38]):
        raise ValueError('Incomplete or mismatched CCD GPU admission')
    cases={'convex_pairs_multiccd', 'convex_pairs_singlecontact', 'grid_stride_box_mesh'}
    rows=result.get('contact_comparisons', [])
    if (len(rows) != 9 or {(r.get('case'), r.get('repeat')) for r in rows}
            != {(c, i) for c in cases for i in range(3)}
            or any(r.get('all_fields_bitwise_equal') is not True or r.get('contact_count', 0) <= 0 for r in rows)):
        raise ValueError('All nonempty raw contact comparisons must pass exactly')
    sizes=result.get('workspace_bytes_summed_over_cases', [])
    if (len(sizes) != 2 or any(type(x) is not int or x <= 0 for x in sizes)
            or sizes[1] >= sizes[0]):
        raise ValueError('Missing actual CCD workspace memory reduction')
    return {'status': 'passed', 'comparisons': 9, 'surface_cases': 38,
            'workspace_reduction': 1-sizes[1]/sizes[0]}


def distinct_box_mesh_pairs(values, geom_types, box_type, mesh_type):
    """Count real per-world collision pairs from immutable contact observations."""
    geoms=np.asarray(values['geom']);worlds=np.asarray(values['worldid'])
    types=np.asarray(geom_types)
    if geoms.shape!=(len(worlds),2) or np.any(geoms<0) or np.any(geoms>=len(types)):
        raise ValueError('Invalid contact geometry identities')
    left,right=types[geoms[:,0]],types[geoms[:,1]]
    selected=((left==box_type)&(right==mesh_type))|((left==mesh_type)&(right==box_type))
    pairs=np.sort(geoms[selected],axis=1)
    identities=np.column_stack((worlds[selected],pairs))
    return int(len(np.unique(identities,axis=0)))
