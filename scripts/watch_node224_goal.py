#!/usr/bin/env python3
"""Event-driven, zero-GPU goal watcher for node224 blind-locomotion runs.

Polls `node224:/home/x/JXC/himloco_blind_state` via passwordless SSH without
touching any local or remote GPU, updates `node224_watcher_state.json`, and
exits cleanly as soon as a milestone (`mid_review_reached`) or terminal event
(`completed`, `paused`, `stopped_or_failed`, or `manual_hold`) occurs.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOLD_FILE = (
    REPO_ROOT
    / "artifacts/experiment/blind_locomotion_v2/2026-11-10/event_driven_wait/MANUAL_AGY_HOLD"
)
DEFAULT_STATE_OUT = (
    REPO_ROOT
    / "artifacts/experiment/blind_locomotion_v2/2026-11-10/event_driven_wait/node224_watcher_state.json"
)
REMOTE_HOST_ALIAS = "node224"
REMOTE_PYTHON = "/home/x/JXC/mjlab_env/bin/python"
REMOTE_CTL = "/home/x/JXC/himloco_blind/scripts/node224_ctl.py"

FATAL_TAIL_PATTERNS = (
    "NanDiagnosticError",
    "OutOfMemoryError",
    "Warp CUDA error",
    "CUDA out of memory",
    "[NaNDiagnostics] pre_step",
    "[NaNDiagnostics] post_step",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def parse_latest_iteration(text: str) -> tuple[int, int] | None:
    """Return `(current_iter, target_iters)` from the last Learning iteration header."""
    matches = re.findall(r"Learning iteration\s+(\d+)/(\d+)", text)
    if not matches:
        return None
    cur, total = matches[-1]
    return int(cur), int(total)


def classify_node224_event(
    status_payload: dict[str, Any],
    latest_iter: int | None,
    *,
    job_id: str | None = None,
    mid_review_iter: int = 3000,
) -> tuple[str | None, dict[str, Any]]:
    """Classify current `node224` status into an actionable watcher event or `None`."""
    job = status_payload.get("active_job") or {}
    pstate = status_payload.get("pause_state") or {}
    him_alive = bool(status_payload.get("him_alive"))
    observed_job_id = job.get("job_id")
    tail_text = "\n".join(status_payload.get("stdout_tail") or ())

    details: dict[str, Any] = {
        "job_id": observed_job_id,
        "him_alive": him_alive,
        "job_status": job.get("status"),
        "pause_status": pstate.get("status"),
        "latest_iter": latest_iter,
        "completed_updates": pstate.get("completed_updates"),
        "target_total_iterations": job.get("target_total_iterations") or pstate.get("target_total_iterations"),
        "checkpoint": pstate.get("checkpoint"),
    }

    if job_id and observed_job_id and observed_job_id != job_id:
        return "stopped_or_failed", {
            **details,
            "reason": f"job_id_mismatch:expected={job_id},observed={observed_job_id}",
        }

    fatal_hit = next((pat for pat in FATAL_TAIL_PATTERNS if pat in tail_text), None)
    if fatal_hit is not None:
        return "stopped_or_failed", {**details, "reason": f"fatal_log:{fatal_hit}"}

    if not him_alive:
        if pstate.get("status") == "completed" or job.get("status") == "completed":
            return "completed", {**details, "reason": pstate.get("reason", "completed")}
        if pstate.get("status") == "paused" or job.get("status") == "paused":
            return "paused", {**details, "reason": pstate.get("reason", "paused")}
        return "stopped_or_failed", {
            **details,
            "reason": "process_exited_without_pause_or_completion"
            if (job or pstate)
            else "no_active_job_recorded",
        }

    if mid_review_iter > 0 and latest_iter is not None and latest_iter >= mid_review_iter:
        return "mid_review_reached", {
            **details,
            "reason": f"reached_mid_review_iter:{latest_iter}>={mid_review_iter}",
        }

    return None, details


def poll_node224_once(*, ssh_timeout: float = 20.0) -> tuple[dict[str, Any], tuple[int, int] | None]:
    """Fetch `him224ctl status --json` and latest `Learning iteration X/Y` in one SSH call."""
    remote_py = (
        "import json, pathlib, re, subprocess\n"
        f"p = subprocess.run([{REMOTE_PYTHON!r}, {REMOTE_CTL!r}, '--local', 'status', '--json'], capture_output=True, text=True, check=True)\n"
        "payload = json.loads(p.stdout)\n"
        "log_path = (payload.get('active_job') or {}).get('stdout_log')\n"
        "iter_pair = None\n"
        "if log_path and pathlib.Path(log_path).is_file():\n"
        "    hits = re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)', pathlib.Path(log_path).read_text(encoding='utf-8', errors='replace'))\n"
        "    if hits:\n"
        "        iter_pair = [int(hits[-1][0]), int(hits[-1][1])]\n"
        "print(json.dumps({'status': payload, 'latest_iter_pair': iter_pair}))\n"
    )
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            REMOTE_HOST_ALIAS,
            f"{REMOTE_PYTHON} - << 'PYEOF'\n{remote_py}PYEOF",
        ],
        capture_output=True,
        text=True,
        timeout=ssh_timeout,
        start_new_session=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"SSH poll failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    pair = data.get("latest_iter_pair")
    parsed = (int(pair[0]), int(pair[1])) if pair else parse_latest_iteration(
        "\n".join((data["status"].get("stdout_tail") or ()))
    )
    return data["status"], parsed


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job-id", default=None, help="Expected active job_id on node224")
    p.add_argument(
        "--mid-review-iter",
        type=int,
        default=3000,
        help="Wake on reaching this live iteration (0 disables)",
    )
    p.add_argument("--poll-seconds", type=float, default=90.0)
    p.add_argument("--max-ssh-errors", type=int, default=5)
    p.add_argument("--hold-file", type=Path, default=DEFAULT_HOLD_FILE)
    p.add_argument("--state-out", type=Path, default=DEFAULT_STATE_OUT)
    p.add_argument("--once", action="store_true", help="Poll once and exit without sleeping")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    consecutive_ssh_errors = 0
    stop_requested = False

    def _on_signal(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    while not stop_requested:
        if args.hold_file.exists():
            payload = {
                "schema": "node224-watcher-state-v1",
                "updated_at_utc": _utc_now(),
                "event": "manual_hold",
                "hold_file": str(args.hold_file),
                "job_id": args.job_id,
            }
            _write_json_atomic(args.state_out, payload)
            print(json.dumps(payload), flush=True)
            return 0

        try:
            status_payload, iter_pair = poll_node224_once()
            consecutive_ssh_errors = 0
            latest_iter = iter_pair[0] if iter_pair else None
            event, details = classify_node224_event(
                status_payload,
                latest_iter,
                job_id=args.job_id,
                mid_review_iter=args.mid_review_iter,
            )
            gpus = status_payload.get("gpu", {}).get("gpus", [])
            gpu_summary = gpus[0] if gpus else {}
            state_doc = {
                "schema": "node224-watcher-state-v1",
                "updated_at_utc": _utc_now(),
                "event": event,
                "details": details,
                "latest_iter_pair": list(iter_pair) if iter_pair else None,
                "gpu": gpu_summary,
                "mem": status_payload.get("mem"),
                "consecutive_ssh_errors": consecutive_ssh_errors,
            }
            _write_json_atomic(args.state_out, state_doc)
            if event is not None or args.once:
                print(json.dumps(state_doc, indent=2), flush=True)
                return 0
        except Exception as exc:
            consecutive_ssh_errors += 1
            err_doc = {
                "schema": "node224-watcher-state-v1",
                "updated_at_utc": _utc_now(),
                "event": "ssh_error_limit" if consecutive_ssh_errors > args.max_ssh_errors else None,
                "job_id": args.job_id,
                "consecutive_ssh_errors": consecutive_ssh_errors,
                "last_error": str(exc),
            }
            _write_json_atomic(args.state_out, err_doc)
            if consecutive_ssh_errors > args.max_ssh_errors or args.once:
                print(json.dumps(err_doc, indent=2), flush=True)
                return 1

        # Sleep in short increments so SIGTERM exits promptly
        sleep_end = time.monotonic() + max(1.0, float(args.poll_seconds))
        while not stop_requested and time.monotonic() < sleep_end:
            if args.hold_file.exists():
                break
            time.sleep(min(2.0, max(0.1, sleep_end - time.monotonic())))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
