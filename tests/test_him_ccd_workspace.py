"""CPU admission must catch changed contacts and capacity-sized scratch."""
from pathlib import Path
import json

import numpy as np
import pytest

from src.experiment_control.ccd_workspace_admission import (
    CONTACT_FLOATS, CONTACT_INTS, compare_contacts, assert_workspace_layout,
)
from scripts.prepare_mujoco_warp_ccd_workspace import (
    SCRATCH_ARGUMENTS, prepare, validate_workspace_index_scope,
)


def contacts(n=4):
    return {**{name: np.arange(n, dtype=np.float32) for name in CONTACT_FLOATS},
            **{name: np.arange(n, dtype=np.int32) for name in CONTACT_INTS}}


def test_comparison_ignores_atomic_record_order_not_numerical_changes():
    a=contacts(); b={k:v[::-1].copy() for k,v in a.items()}
    assert compare_contacts(a,b)['all_fields_bitwise_equal']
    b['friction'][0]+=np.float32(1e-6)
    with pytest.raises(ValueError,match='Contact bytes differ'):compare_contacts(a,b)


def test_missing_or_nonfinite_contacts_are_never_accepted():
    a=contacts(); b={k:v[:-1] for k,v in a.items()}
    with pytest.raises(ValueError,match='population'):compare_contacts(a,b)
    a['dist'][0]=np.nan
    with pytest.raises(ValueError,match='Nonfinite'):compare_contacts(a,a)


def test_original_capacity_sized_scratch_is_red_but_lane_layout_is_green():
    a=[dict(shape=[10000,4],bytes=160000,ccd_capacity=10000) for _ in range(17)]
    with pytest.raises(ValueError,match='actual execution lanes'):assert_workspace_layout(a,persistent=True,executed_grid_sizes=[128])
    b=[dict(shape=[128,4],bytes=2048,ccd_capacity=10000) for _ in range(17)]
    assert assert_workspace_layout(b,persistent=True,executed_grid_sizes=[64,128])==dict(rows=128,bytes=34816)
    assert assert_workspace_layout(a,persistent=False)['rows']==10000


def test_preparation_rejects_an_unknown_parent_before_creating_output(tmp_path):
    src=tmp_path/'parent'; (src/'mujoco_warp/_src').mkdir(parents=True)
    (src/'mujoco_warp/_src/collision_convex.py').write_text('unreviewed source')
    destination=tmp_path/'prepared'
    with pytest.raises(ValueError,match='parent source differs'):prepare(src,destination)
    assert not destination.exists()


def test_patch_retains_full_capacity_overflow_and_all_geometry_algorithms():
    root=Path(__file__).resolve().parents[1]/'patches/mujoco_warp_3_11_ccd_workspace'
    manifest=json.loads((root/'manifest.json').read_text())
    patch=(root/'persistent_workspace.patch').read_text()
    removed=[line[1:] for line in patch.splitlines() if line.startswith('-') and not line.startswith('---')]
    assert len(manifest['parent_sha256'])==len(manifest['patched_sha256'])==64
    assert not any('ccdid >=' in line or 'OverflowType' in line or 'gjk_phase(' in line or 'epa_phase(' in line for line in removed)
    assert '+    scratchid: int,' in patch
    assert '+        tid,' in patch
    assert not any('wp.tid()' in line and line.startswith('+') for line in patch.splitlines())
    assert sum('shape=(nworkspace,' in line and line.startswith('+') for line in patch.splitlines())==17


def test_exact_isolated_preparation_changes_only_registered_file(tmp_path):
    import difflib
    import hashlib
    src=tmp_path/'parent'; (src/'mujoco_warp/_src').mkdir(parents=True)
    rel='mujoco_warp/_src/collision_convex.py'
    helper = workspace_helper()
    before = helper + 'rows = capacity\n'
    after = helper + 'rows = lanes\n'
    (src/rel).write_text(before)
    (src/'mujoco_warp/_src/unchanged.py').write_text('preserve = True\n')
    patches=tmp_path/'patches';patches.mkdir()
    (patches/'manifest.json').write_text(json.dumps(dict(changed_source=rel,
        parent_sha256=hashlib.sha256(before.encode()).hexdigest(),
        patched_sha256=hashlib.sha256(after.encode()).hexdigest())))
    (patches/'persistent_workspace.patch').write_text(''.join(difflib.unified_diff(
        before.splitlines(True),after.splitlines(True),fromfile='a/'+rel,tofile='b/'+rel)))
    dest=tmp_path/'prepared';result=prepare(src,dest,patches)
    assert (src/rel).read_text()==before
    assert (dest/rel).read_text()==after
    assert result['changed_sources']==[rel]
    assert result['numerical_admission']=='not_yet_tested'
    with pytest.raises(FileExistsError):prepare(src,dest,patches)


def test_empty_contacts_compare_without_implying_nonempty_gpu_admission():
    assert compare_contacts(contacts(0),contacts(0))['contact_count']==0


def test_gpu_receipt_requires_all_cases_and_exact_dependency_identity():
    from src.experiment_control.ccd_workspace_admission import validate_gpu_admission
    state=dict(status='needs_diagnosis', stage='ccd_workspace_admitted',
               training_started=False, child_pid=None)
    result=dict(status='passed', original_convex_sha256='a'*64, prepared_convex_sha256='b'*64,
        unchanged_capacity_and_iterations=True, no_learning_updates=True,
        analytical_surface_cases_per_dependency=[38,38], workspace_bytes_summed_over_cases=[10000,100],
        contact_comparisons=[dict(case=c,repeat=i,all_fields_bitwise_equal=True,contact_count=100)
            for c in ['convex_pairs_multiccd','convex_pairs_singlecontact','grid_stride_box_mesh'] for i in range(3)])
    kwargs=dict(original_sha256='a'*64,prepared_sha256='b'*64)
    assert validate_gpu_admission(result,state,**kwargs)['status']=='passed'
    with pytest.raises(ValueError):validate_gpu_admission({**result,'prepared_convex_sha256':'c'*64},state,**kwargs)
    with pytest.raises(ValueError):validate_gpu_admission({**result,'contact_comparisons':result['contact_comparisons'][:-1]},state,**kwargs)
    with pytest.raises(ValueError):validate_gpu_admission(result,{**state,'status':'running'},**kwargs)


def test_warp_helper_must_receive_index_from_its_kernel():
    from scripts.prepare_mujoco_warp_ccd_workspace import validate_kernel_index_scope
    with pytest.raises(ValueError,match='helper cannot read'):
        validate_kernel_index_scope('@wp.func\ndef bad():\n    return wp.tid()\n')
    validate_kernel_index_scope('@wp.func\ndef helper(lane: int):\n    return lane\n@wp.kernel\ndef good():\n    helper(wp.tid())\n')


def test_small_batch_may_cap_execution_width_at_capacity():
    a=[dict(shape=[128,4],bytes=2048,ccd_capacity=128) for _ in range(17)]
    assert assert_workspace_layout(a,persistent=True,executed_grid_sizes=[128])['rows']==128
    with pytest.raises(ValueError,match='actual execution lanes'):
        assert_workspace_layout(a,persistent=True)


def test_real_ccd_pair_count_uses_raw_contacts_not_unavailable_backend_internals():
    from src.experiment_control.ccd_workspace_admission import distinct_box_mesh_pairs
    values=dict(geom=np.array([[0,1],[1,0],[0,1],[2,1],[0,2]]),worldid=np.array([0,0,1,0,0]))
    assert distinct_box_mesh_pairs(values,np.array([6,7,6]),6,7)==3


def workspace_helper():
    arguments = ', '.join(('scratchid', 'ccdid', 'column', *SCRATCH_ARGUMENTS))
    accesses = '\n'.join(f'    view = {name}[scratchid]' for name in SCRATCH_ARGUMENTS)
    return f'def eval_ccd_write_contact({arguments}):\n{accesses}\n'


@pytest.mark.parametrize('name', SCRATCH_ARGUMENTS)
@pytest.mark.parametrize('index', ['ccdid', 'ccdid, column'])
def test_scratch_row_index_is_validated_in_both_1d_and_2d_accesses(name, index):
    source = workspace_helper().replace(f'{name}[scratchid]', f'{name}[{index}]')
    with pytest.raises(ValueError, match='first index must be scratchid'):
        validate_workspace_index_scope(source)


def test_scratch_second_index_remains_an_algorithm_index():
    source = workspace_helper().replace('epa_face_in[scratchid]',
                                        'epa_face_in[scratchid, column]')
    validate_workspace_index_scope(source)
    # The original capacity counter remains legal and must not become a lane counter.
    source += '\ndef capacity_check(ccdid, capacity):\n    return ccdid >= capacity\n'
    validate_workspace_index_scope(source)


def test_source_gate_rejects_missing_or_unexamined_scratch():
    with pytest.raises(ValueError, match='exactly one'):
        validate_workspace_index_scope('rows = lanes\n')
    source = workspace_helper().replace('view = epa_face_in[scratchid]', 'view = None')
    with pytest.raises(ValueError, match='every CCD scratch'):
        validate_workspace_index_scope(source)
