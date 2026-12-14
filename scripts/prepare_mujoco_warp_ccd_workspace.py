"""Prepare an isolated, exact-source CCD workspace layout; never patch a live package."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PATCH_DIRECTORY = ROOT / 'patches/mujoco_warp_3_11_ccd_workspace'

SCRATCH_ARGUMENTS = (
    'epa_vert_in', 'epa_vert_index_in', 'epa_face_in', 'epa_pr_in',
    'epa_norm2_in', 'epa_horizon_in', 'multiccd_polygon_in',
    'multiccd_clipped_in', 'multiccd_pnormal_in', 'multiccd_pdist_in',
    'multiccd_idx1_in', 'multiccd_idx2_in', 'multiccd_n1_in',
    'multiccd_n2_in', 'multiccd_endvert_in', 'multiccd_face1_in',
    'multiccd_face2_in',
)


def validate_workspace_index_scope(source):
    """Every scratch view, including a 2D element, belongs to its kernel lane."""
    helpers = [node for node in ast.walk(ast.parse(source))
               if isinstance(node, ast.FunctionDef)
               and node.name == 'eval_ccd_write_contact']
    if len(helpers) != 1:
        raise ValueError('Expected exactly one CCD workspace helper')
    helper = helpers[0]
    arguments = {arg.arg for arg in helper.args.args}
    if not set(SCRATCH_ARGUMENTS) <= arguments or 'scratchid' not in arguments:
        raise ValueError('CCD workspace helper arguments are incomplete')
    accessed = set()
    for node in ast.walk(helper):
        if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id in SCRATCH_ARGUMENTS):
            continue
        first = node.slice.elts[0] if isinstance(node.slice, ast.Tuple) else node.slice
        if not (isinstance(first, ast.Name) and first.id == 'scratchid'):
            raise ValueError(f'CCD scratch first index must be scratchid: '
                             f'{node.value.id} at line {node.lineno}')
        accessed.add(node.value.id)
    if accessed != set(SCRATCH_ARGUMENTS):
        raise ValueError('Not every CCD scratch argument has a validated lane index')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_inventory(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted((Path(root)/'mujoco_warp').rglob('*.py'))}


def validate_kernel_index_scope(source):
    """Warp permits tid() only in kernels; helpers must receive the lane index."""
    tree=ast.parse(source)
    for function in ast.walk(tree):
        if not isinstance(function,(ast.FunctionDef,ast.AsyncFunctionDef)):
            continue
        if not any(isinstance(d,ast.Attribute) and isinstance(d.value,ast.Name)
                   and d.value.id=='wp' and d.attr=='func' for d in function.decorator_list):
            continue
        for call in ast.walk(function):
            if (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
                    and isinstance(call.func.value,ast.Name) and call.func.value.id=='wp'
                    and call.func.attr=='tid'):
                raise ValueError('Warp helper cannot read kernel thread index: '+function.name)


def prepare(parent, destination, patch_directory=PATCH_DIRECTORY):
    parent, destination, patch_directory = map(Path, (parent, destination, patch_directory))
    manifest = json.loads((patch_directory/'manifest.json').read_bytes())
    relative = manifest['changed_source']
    if sha(parent/relative) != manifest['parent_sha256']:
        raise ValueError('CCD parent source differs from the explicitly admitted reference')
    if destination.exists():
        raise FileExistsError('Never overwrite or reuse an existing dependency release')
    git = shutil.which('git')
    if git is None:
        raise FileNotFoundError('Exact patch application requires git; no output was created')
    before = source_inventory(parent)
    shutil.copytree(parent, destination, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
    # Exact parent/output hashes are mandatory; git never fixes source whitespace.
    patch = str((patch_directory/'persistent_workspace.patch').resolve())
    subprocess.run([git, 'apply', '--check', '--whitespace=nowarn', patch], cwd=destination, check=True)
    subprocess.run([git, 'apply', '--whitespace=nowarn', patch], cwd=destination, check=True)
    validate_kernel_index_scope((destination/relative).read_text())
    validate_workspace_index_scope((destination/relative).read_text())
    after = source_inventory(destination)
    if sha(destination/relative) != manifest['patched_sha256']:
        raise ValueError('Patched CCD source differs from the preregistered output')
    changed = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    if changed != {relative}:
        raise ValueError(f'Unexpected dependency changes: {sorted(changed)}')
    result = dict(schema='him-ccd-workspace-isolated-dependency-v1', parent=str(parent.resolve()),
                  destination=str(destination.resolve()), parent_sources=before, prepared_sources=after,
                  patch_sha256=sha(patch_directory/'persistent_workspace.patch'),
                  changed_sources=sorted(changed), numerical_admission='not_yet_tested')
    (destination/'himloco_ccd_workspace_preparation.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True, type=Path)
    parser.add_argument('--destination', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.parent, args.destination), indent=2))


if __name__ == '__main__':
    main()
