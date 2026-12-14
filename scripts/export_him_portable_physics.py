"""Export the *unchanged* Go2 fixture with lossless native assets and verify it.

This is a server CPU admission check, not a training or scoring path. The
in-memory specification and its MJB are controls. A readable XML is not an
admitted fixture: model, options, arrays and the archived native CPU step
must match without tolerance or repairs of the reloaded model.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import struct
import sys
import xml.etree.ElementTree as ET

SCHEMA = 'him-portable-physics-exact-admission-v1'
CORE_VERSION = '3.11.0'
XML_DOUBLE_DIGITS = 17
MODEL_FIELDS = (
    'body_mass', 'body_inertia', 'body_ipos', 'body_pos', 'body_quat', 'body_iquat', 'body_parentid',
    'body_subtreemass', 'geom_type', 'geom_size', 'geom_pos', 'geom_quat', 'geom_friction', 'geom_condim',
    'geom_priority', 'geom_contype', 'geom_conaffinity', 'geom_solref', 'geom_solimp', 'geom_bodyid',
    'geom_dataid', 'geom_matid', 'jnt_range', 'jnt_axis', 'jnt_pos', 'dof_armature', 'dof_damping',
    'dof_frictionloss', 'actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange', 'actuator_ctrlrange',
    'actuator_trnid', 'hfield_size', 'hfield_data', 'hfield_adr', 'hfield_nrow', 'hfield_ncol', 'qpos0',
    'qpos_spring', 'mesh_vert', 'mesh_face', 'mesh_normal', 'mesh_pos', 'mesh_quat', 'sensor_type',
    'sensor_objtype', 'sensor_objid', 'sensor_dim', 'sensor_adr', 'tex_data', 'tex_adr', 'tex_width',
    'tex_height', 'tex_nchannel', 'tex_type', 'mat_texid', 'mat_texrepeat', 'mat_rgba', 'mat_texuniform',
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def png_rgb8(data, width, height):
    from PIL import Image

    check(width > 0 and height > 0 and len(data) == width * height * 3, 'Invalid packed RGB8 texture')
    out = io.BytesIO()
    Image.frombytes('RGB', (width, height), data).save(out, format='PNG')
    raw = out.getvalue()
    with Image.open(io.BytesIO(raw)) as decoded:
        check(decoded.mode == 'RGB' and decoded.size == (width, height) and decoded.tobytes() == data,
              'PNG codec does not preserve the pixel bytes')
    return raw


def binary_heightfield(samples, nrow, ncol):
    """MuJoCo format: dimensions, then the row-major float32 elevation samples."""
    import numpy as np

    a = np.asarray(samples, dtype='<f4')
    check(nrow > 0 and ncol > 0 and a.shape == (nrow*ncol,) and np.isfinite(a).all(),
          'Invalid finite row-major heightfield')
    return struct.pack('<ii', nrow, ncol) + a.tobytes()


def asset_leaf(ref):
    name = PurePosixPath(ref)
    check(bool(ref) and ref == name.name and '\\' not in ref and ref not in ('.', '..'),
          f'Expected a self-contained basename, got {ref!r}')
    return ref


def externalize(spec, mesh_assets):
    """Change only how asset bytes are obtained; keep all materials and physics."""
    import mujoco

    check(not spec.meshdir and not spec.texturedir, 'This fixture requires resolved asset directory roots')
    assets = {**spec.assets, **mesh_assets}
    transformations = {'textures': [], 'heightfields': []}
    material_assignment = [(m.name, tuple(m.textures)) for m in spec.materials]
    for i, tex in enumerate(spec.textures):
        # A compiled builtin can expose its derived pixel buffer. It is not a user buffer.
        if not tex.data or tex.file or tex.builtin != mujoco.mjtBuiltin.mjBUILTIN_NONE:
            continue
        check(tex.type == mujoco.mjtTexture.mjTEXTURE_2D and tex.nchannel == 3 and not tex.hflip and not tex.vflip,
              f'Unsupported source buffer encoding: {tex.name}')
        ref = f'fixture_texture_{i:04d}.png'
        check(ref not in assets, f'Asset name collision: {ref}')
        raw = bytes(tex.data)
        assets[ref] = png_rgb8(raw, tex.width, tex.height)
        transformations['textures'].append({'asset':ref, 'source_pixel_sha256':hashlib.sha256(raw).hexdigest()})
        tex.data = b''
        tex.file = ref
    for i, field in enumerate(spec.hfields):
        if not len(field.userdata) or field.file:
            continue
        ref = f'fixture_heightfield_{i:04d}.bin'
        check(ref not in assets, f'Asset name collision: {ref}')
        assets[ref] = binary_heightfield(field.userdata, field.nrow, field.ncol)
        transformations['heightfields'].append({'asset':ref, 'rows':field.nrow, 'cols':field.ncol,
            'source_samples_sha256':hashlib.sha256(assets[ref][8:]).hexdigest()})
        field.file = ref
        field.userdata = []
        field.nrow = field.ncol = 0
    check(material_assignment == [(m.name, tuple(m.textures)) for m in spec.materials], 'Material references altered')
    spec.assets = assets
    return transformations


def pinned_mesh_assets(spec, root, source_hashes):
    base = root/'src/assets/robots/unitree_go2/xmls/assets'
    names = {asset_leaf(m.file) for m in spec.meshes if m.file}
    result = {}
    for name in sorted(names):
        p = base/name
        check(source_hashes.get(str(p.relative_to(root))) == sha(p), f'Unverified source mesh {name}')
        result[name] = p.read_bytes()
    return result


def array_diffs(a, b, fields):
    import numpy as np

    out = {}
    for k in fields:
        x,y=(np.asarray(getattr(v,k)) for v in (a,b))
        if x.shape!=y.shape or x.dtype!=y.dtype:
            out[k]={'source_shape':list(x.shape), 'target_shape':list(y.shape),
                    'source_dtype':str(x.dtype), 'target_dtype':str(y.dtype)}
        elif x.tobytes()!=y.tobytes():
            check(np.isfinite(x).all() and np.isfinite(y).all(), f'Nonfinite compiled field: {k}')
            delta=np.abs(x.astype('float64')-y.astype('float64'))
            out[k]={'numeric_changes':int(np.count_nonzero(delta)), 'size':x.size,
                    'max_abs_delta':float(np.max(delta,initial=0.0)),
                    'first_changed_indices':np.flatnonzero(delta.ravel())[:8].tolist()}
    return out


def copy_options(spec, model, fields):
    import numpy as np

    for k in fields:
        x,y=getattr(spec.option,k),getattr(model.opt,k)
        if isinstance(x,np.ndarray):
            x[:]=y
        else:
            setattr(spec.option,k,y)


@contextmanager
def native_full_precision_xml(core_path):
    """Use 3.11's own FullFloatPrecision setting in this export process only."""
    lib = ctypes.CDLL(str(core_path))
    get = lib._mjPRIVATE__get_xml_precision
    get.argtypes = []; get.restype = ctypes.c_int
    set_ = lib._mjPRIVATE__set_xml_precision
    set_.argtypes = [ctypes.c_int]; set_.restype = None
    previous = get()
    try:
        set_(XML_DOUBLE_DIGITS)
        check(get() == XML_DOUBLE_DIGITS, 'Native XML precision was not applied')
        yield
    finally:
        set_(previous)
        check(get() == previous, 'Native XML precision was not restored')


def write_bundle(spec, directory, core_path):
    from mjlab.utils.xml import fix_spec_xml

    # The default writer cannot round-trip arbitrary double geometry, even if
    # all large arrays are externalized. Do not rewrite named fields afterward.
    with native_full_precision_xml(core_path):
        xml = fix_spec_xml(spec.to_xml())
    root = ET.fromstring(xml)
    compiler = root.find('compiler')
    check(compiler is not None and all(not compiler.get(k) for k in ('assetdir','meshdir','texturedir')),
          'Bundle is not self-contained under its own root')
    check(not list(root.iter('include')), 'The flattened fixture may not rely on external XML includes')
    refs = {asset_leaf(el.attrib['file']) for el in root.iter() if 'file' in el.attrib}
    check(refs <= spec.assets.keys(), f'Unpackaged model references: {sorted(refs - spec.assets.keys())}')
    check(all(not any(k.startswith('file') and k!='file' for k in el.attrib) for el in root.iter()),
          'Multi-file assets are outside the verified fixture schema')
    directory.mkdir(exist_ok=False)
    p = directory/'scene.xml'
    p.write_text(xml)
    for k in sorted(refs):
        (directory/k).write_bytes(spec.assets[k])
    return p


def verify_archived_step(model, cfg, probe, case, archive):
    """A native CPU step from the archived integration state and native layout."""
    import mujoco
    import mujoco_warp as mjw
    import numpy as np
    import warp as wp
    from src.nan_diagnostics import MUJOCO_STATE_LIMIT_FIELDS, OUTPUT_FIELDS

    with np.load(case['inputs'], allow_pickle=False) as f:
        source={k:f[k] for k in case['integration_fields']}
    with np.load(case['stock_step'], allow_pickle=False) as f:
        reference={k:f[k] for k in f.files}
    check(probe.bytes_digest(source) == case['input_state_sha256'], 'Integration archive fingerprint not reproduced')
    mjd=mujoco.MjData(model)
    mujoco.mj_forward(model,mjd)
    with wp.ScopedDevice('cpu'):
        wm=mjw.put_model(model)
        cfg.sim.apply_wp_opt(wm.opt)
        model_arrays=probe.native_arrays(wm,wp)
        model_sha=probe.bytes_digest({k:a.numpy() for k,a in model_arrays.items() if a.size})
        check(model_sha==case['compiled_model_array_sha256'],'Reloaded native device model differs from the archived fixture')
        wd=mjw.put_data(model,mjd,nworld=case['worlds'],nconmax=cfg.sim.nconmax,njmax=cfg.sim.njmax)
        for k,a in source.items():
            v=getattr(wd,k)
            check(a.shape==v.numpy().shape and a.dtype==v.numpy().dtype,f'Input field layout differs: {k}')
            if v.size:
                wp.copy(v,wp.array(a,dtype=v.dtype,device='cpu'))
        before={k:getattr(wd,k).numpy().copy() for k in source}
        np.savez(archive/'native_pre_step.npz', **before)
        check(probe.bytes_digest(before)==case['input_state_sha256'], 'Restoring integration bytes failed')
        check(all(np.isfinite(a).all() for a in before.values()) and
              all(np.all(np.abs(before[k])<=mujoco.mjMAXVAL) for k in ('qpos','qvel')), 'Invalid pre-step numerical state')
        mjw.step(wm,wd)
        after={k:getattr(wd,k).numpy().copy() for k in OUTPUT_FIELDS}
        np.savez(archive/'native_post_numerical.npz', **after)
        check(all(np.isfinite(a).all() for a in after.values()) and
              all(np.all(np.abs(after[k])<=mujoco.mjMAXVAL) for k in MUJOCO_STATE_LIMIT_FIELDS),
              'Invalid post-step numerical state; original state archived')
        result,capacity=probe.sample_solve(wd)
        np.savez(archive/'native_post_step.npz', **result)
    matches=probe.bytes_digest(result)==probe.bytes_digest(reference)
    return {'bitwise_equal': matches,'sample_sha256':probe.bytes_digest(result),
            'reference_sha256':probe.bytes_digest(reference),'capacity':capacity,
            'numeric_and_contact_deltas':None if matches else probe.compare_solves(reference,result,case['worlds'])}


def check_scene(plan, case, root, out, probe, row, core_path):
    import mujoco
    from mjlab.scene import Scene
    from mjlab.utils.spec import _OPTION_FIELDS
    from src.benchmarks.blind_loco.runner import compiled_physics_sha
    from src.benchmarks.him_tracking.protocol import terrain_bank
    from src.benchmarks.him_tracking.terrains import make_environment_cfg

    cfg=make_environment_cfg(terrain_bank(case['kind']),case['worlds'],plan['history_length'],plan['seed'])
    scene=Scene(cfg.scene,device='cpu')
    origin=scene.compile()
    cfg.sim.mujoco.apply(origin)
    signature=compiled_physics_sha(origin)
    check(signature==case['physics_sha256'],'Original scene fingerprint differs from frozen assessment')
    row.update(original_physics_sha256=signature,num_fields=len(MODEL_FIELDS),num_options=len(_OPTION_FIELDS),stage='externalize')
    spec=scene.spec.copy()
    copy_options(spec,origin,_OPTION_FIELDS)
    materials=(origin.nmat,origin.ntex)
    row['converted']=externalize(spec,pinned_mesh_assets(spec,root,plan['source_hashes']))
    check(materials==(len(spec.materials),len(spec.textures)),'Original materials or textures not retained')
    converted=spec.compile()
    row['before_xml']={'physics_sha256':compiled_physics_sha(converted),
                       'model_diffs':array_diffs(origin,converted,MODEL_FIELDS),
                       'option_diffs':array_diffs(origin.opt,converted.opt,_OPTION_FIELDS)}
    check(row['before_xml']['physics_sha256']==signature and
          not (row['before_xml']['model_diffs'] or row['before_xml']['option_diffs']),
          'Asset representation changed the compiled scene before XML; do not proceed')
    row['stage']='serialize_and_reload'
    p=write_bundle(spec,out/'bundle',core_path)
    reloaded=mujoco.MjModel.from_xml_path(str(p))
    px=compiled_physics_sha(reloaded)
    diffs=array_diffs(origin,reloaded,MODEL_FIELDS); opts=array_diffs(origin.opt,reloaded.opt,_OPTION_FIELDS)
    row['after_xml']={'physics_sha256':px,'model_diffs':diffs,'option_diffs':opts,
                      'file_sha256':{f.name:sha(f) for f in sorted(p.parent.iterdir())}}
    row['xml_physics_passed']=px==signature and not (diffs or opts)
    if row['xml_physics_passed']:
        row['stage']='replay'
        row['native_cpu_step']=verify_archived_step(reloaded,cfg,probe,case,out)
        row['passed']=row['native_cpu_step']['bitwise_equal']
    else:
        row['native_cpu_step']=None
    row['stage']='verified' if row['passed'] else 'not_admitted'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True)
    p.add_argument('--core-sha256',required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(Path.cwd()))
    from scripts.run_blind_locomotion_campaign import ROOT
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance, validate_selected_runtime, write_json
    from src.experiment_control.server_runtime import require_server_workspace
    from src.mujoco_warp_runtime import configure_runtime, verify_runtime

    root=require_server_workspace(ROOT)
    check(root==Path.cwd() and root.name=='4.1' and os.environ.get('CUDA_VISIBLE_DEVICES')=='',
          'Requires frozen server CPU with CUDA hidden')
    check(sha(args.plan)==args.plan_sha256,'Wrong solve-boundary plan bytes')
    plan=json.loads(args.plan.read_text())
    check(plan['schema']=='him-native-solve-boundary-v1' and plan['source_root']==str(root), 'Wrong parent plan')
    check(all(sha(Path(k))==v for k,v in plan['immutable_inputs'].items()) and
          all(sha(root/k)==v for k,v in plan['source_hashes'].items()),'Frozen source or raw archive changed')
    args.out=args.out.resolve(); base=Path(plan['output']).parent
    check(args.out.parent==base and args.out.name.startswith('portable_physics_4_1_'), 'Review staging is outside allowed scope')
    check(not any((d/m).exists() for d in (base,base/'event_driven_wait',Path(plan['output'])) for m in ('PAUSE','STOP','MANUAL_GOAL_HOLD')),
          'Manual hold; fixture not allowed')
    validate_selected_runtime(root/'mujoco_warp.runtime.local.json')
    configure_runtime(); runtime=verify_runtime();validate_runtime_provenance(runtime)
    import mujoco
    import torch
    import warp as wp
    check(not torch.cuda.is_available() and not wp.is_cuda_available(), 'CUDA cannot be visible in CPU qualification')
    core=Path(mujoco.__file__).resolve().parent / f'libmujoco.so.{CORE_VERSION}'
    check(mujoco.__version__==mujoco.mj_versionString()==CORE_VERSION and sha(core)==args.core_sha256,
          'Full-precision writer is admitted only for these exact core bytes')
    probe_spec=importlib.util.spec_from_file_location('frozen_native_probe',plan['reference_tools'])
    probe=importlib.util.module_from_spec(probe_spec);probe_spec.loader.exec_module(probe)
    args.out.mkdir(exist_ok=False)
    result={'schema':SCHEMA,'status':'running','device':'cpu','policy_loaded':False,'scored_trials':0,'runtime':runtime,
            'plan_sha256':args.plan_sha256,'tool_sha256':sha(__file__),
            'core_library':str(core),'core_sha256':args.core_sha256,'xml_double_digits':XML_DOUBLE_DIGITS,'cases':[]}
    write_json(args.out/'result.json',result)
    try:
        for case in plan['cases']['cpu']:
            out=args.out/case['kind'];out.mkdir()
            row={'condition':case['condition'],'passed':False,'stage':'build','xml_physics_passed':False}
            result['cases'].append(row)
            try:
                check_scene(plan,case,root,out,probe,row,core)
            except (ValueError,mujoco.FatalError) as e:
                row['error']=f'{type(e).__name__}: {e}'
            write_json(args.out/'result.json',result)
        result['status']='admitted_cpu_only' if all(r['passed'] for r in result['cases']) else 'completed_not_admitted'
    except BaseException as e:
        result.update(status='failed',error=f'{type(e).__name__}: {e}')
        raise
    finally:
        write_json(args.out/'result.json',result)


if __name__=='__main__':
    main()
