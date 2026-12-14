"""Read-only CUDA allocation receipts at explicit initialization boundaries."""
from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime, timezone


def snapshot(path: Path, stage: str):
    import torch
    import warp as wp
    free, total = torch.cuda.mem_get_info()
    item = dict(stage=stage, time_utc=datetime.now(timezone.utc).isoformat(), free_bytes=free, total_bytes=total,
        torch_allocated_bytes=torch.cuda.memory_allocated(), torch_reserved_bytes=torch.cuda.memory_reserved(),
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        warp_pool_used_bytes=wp.get_mempool_used_mem_current('cuda:0'),
        warp_pool_high_bytes=wp.get_mempool_used_mem_high('cuda:0'))
    with Path(path).open('a') as stream:
        stream.write(json.dumps(item)+'\n')
    print('[MemoryAudit] '+json.dumps(item), flush=True)
    return item
