"""仅用CPU回放已保存的完整HIM辅助小批量；不启动环境或训练。"""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    from src.experiment_control.him_auxiliary_audit import replay_auxiliary_snapshot
    print(json.dumps(replay_auxiliary_snapshot(args.snapshot_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
