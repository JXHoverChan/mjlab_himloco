"""CPU-only, explicit return-to-EPTE checkpoint migration with learned-state proof."""
from __future__ import annotations

import argparse
from copy import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import struct


def learned_state_digest(package):
    """Hash every field except the explicitly replaced curriculum and its receipt."""
    import torch
    h = hashlib.sha256()

    def visit(value):
        h.update(type(value).__name__.encode() + b'\0')
        if isinstance(value, torch.Tensor):
            x = value.detach().cpu().contiguous()
            h.update(str((str(x.dtype), tuple(x.shape))).encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            for key in sorted(value, key=lambda k: (type(k).__name__, repr(k))):
                visit(key)
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            h.update(str(len(value)).encode())
            for item in value:
                visit(item)
        elif isinstance(value, float):
            h.update(struct.pack('!d', value))
        elif isinstance(value, (str, int, bool, type(None))):
            h.update(repr(value).encode())
        else:
            raise TypeError('Unsupported checkpoint evidence type: ' + type(value).__name__)
    view = copy(package)
    infos = copy(package.get('infos') or {})
    infos.pop('lp_acrl', None)
    infos.pop('lp_score_migration', None)
    view['infos'] = infos
    visit(view)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-checkpoint', type=Path, required=True)
    p.add_argument('--expected-sha256', required=True)
    p.add_argument('--output-checkpoint', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--new-version', required=True)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Offline migration requires CUDA_VISIBLE_DEVICES to be empty')
    if args.output_checkpoint.exists() or args.receipt.exists():
        raise FileExistsError('Never overwrite a checkpoint or migration receipt')
    data = args.source_checkpoint.read_bytes()
    if hashlib.sha256(data).hexdigest() != args.expected_sha256:
        raise RuntimeError('Parent checkpoint identity changed')
    import torch
    from src.experiment_control.him_score_migration import reset_return_windows_for_epte
    torch.set_num_threads(2)
    package = torch.load(args.source_checkpoint, map_location='cpu', weights_only=False)
    before = learned_state_digest(package)
    state, migration = reset_return_windows_for_epte(package['infos']['lp_acrl'])
    migration.update(parent_checkpoint=str(args.source_checkpoint.resolve()),
                     parent_checkpoint_sha256=args.expected_sha256,
                     new_version=args.new_version,
                     parent_successful_update_counter_preserved=True,
                     created_at_utc=datetime.now(timezone.utc).isoformat())
    package['infos']['lp_acrl'] = state
    package['infos']['lp_score_migration'] = migration
    if learned_state_digest(package) != before:
        raise RuntimeError('Migration modified learned state or update counters')
    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_checkpoint.with_suffix('.pt.tmp')
    torch.save(package, temporary)
    reloaded = torch.load(temporary, map_location='cpu', weights_only=False)
    after = learned_state_digest(reloaded)
    if after != before or torch.cuda.is_initialized():
        raise RuntimeError('Serialized learned-state identity or CPU-only contract failed')
    temporary.replace(args.output_checkpoint)
    receipt = {**migration, 'status': 'passed', 'learned_state_before_sha256': before,
               'learned_state_after_sha256': after,
               'output_checkpoint': str(args.output_checkpoint.resolve()),
               'output_checkpoint_sha256': hashlib.sha256(args.output_checkpoint.read_bytes()).hexdigest(),
               'cuda_initialized': False}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
