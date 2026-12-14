"""Local, event-driven wake-up watcher for Antigravity (AGY) goal continuation.

This script never runs simulation, never consumes LLM tokens while waiting, and
forces ``CUDA_VISIBLE_DEVICES=""`` so local GPUs are never touched. It polls
only the read-only remote state JSON on ``runner-29155727`` and delivers wake
events to the owning AGY conversation via stdout exit (managed background task)
and ``agentapi send-message``.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from scripts.watch_lp_acrl_goal import (  # noqa: E402
  ROOT,
  SERVER,
  TERMINAL,
  current_campaign_matches,
  now,
  pending_events,
  run_monitored_command,
  selected_events,
  validate_handled_events,
  validate_remote_state_path,
  write,
)

DEFAULT_CONVERSATION_ID = "773a35e5-e157-40b2-950a-158b8eeee640"
DEFAULT_AGENTAPI = "/home/hcp/.gemini/antigravity/bin/agentapi"
DEFAULT_FROZEN_CONTRACT = (
  ROOT / "artifacts/experiment/blind_locomotion_v2/2026-11-10/goal_contract.json"
)
DEFAULT_MANUAL_HOLD = (
  ROOT / "artifacts/experiment/blind_locomotion_v2/2026-11-10/event_driven_wait/MANUAL_AGY_HOLD"
)
DEFAULT_GOVERNANCE_ADDENDUM = (
  ROOT
  / "artifacts/experiment/blind_locomotion_v2/2026-11-10/event_driven_wait/agy_governance_addendum_v1.json"
)
DEFAULT_GOAL_DOC = ROOT / "GOAL.md"
_LS_ENV_KEYS = (
  "ANTIGRAVITY_LS_ADDRESS",
  "ANTIGRAVITY_CSRF_TOKEN",
  "ANTIGRAVITY_LS_VERSION",
  "ANTIGRAVITY_AGENTAPI_EXE",
)


def run_clean_pg_command(
  command: list[str], *, timeout: float
) -> subprocess.CompletedProcess[str]:
  """Run a command in its own process group and clean up any lingering ProxyCommand children."""
  child = subprocess.Popen(
    command,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    start_new_session=True,
  )
  try:
    try:
      stdout, stderr = child.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as error:
      try:
        os.killpg(child.pid, signal.SIGTERM)
      except ProcessLookupError:
        pass
      try:
        stdout, stderr = child.communicate(timeout=2)
      except subprocess.TimeoutExpired:
        try:
          os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
          pass
        stdout, stderr = child.communicate()
      raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr) from error
    return subprocess.CompletedProcess(command, child.returncode, stdout, stderr)
  finally:
    try:
      os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
      pass


def read_remote_state_agy(path: str, *, include_plan_contract: bool = False) -> dict[str, Any]:
  """Read remote campaign state over SSH while reaping any ProxyCommand jump-host children."""
  probe = (
    "import hashlib,json,pathlib; "
    + "state_path=pathlib.Path("
    + repr(path)
    + "); s=json.loads(state_path.read_text()); "
    + 'pid=s.get("driver_pid"); '
    + "valid=isinstance(pid,int) and not isinstance(pid,bool) and pid>0; "
    + 'p=pathlib.Path("/proc")/str(pid)/"cmdline"; '
    + 's["_watcher_process"]={"driver_pid":pid,"driver_exists":p.exists() if valid else None, '
    + '"user_hold":any((d/n).exists() for d in (state_path.parent,state_path.parent.parent) for n in ("PAUSE","STOP"))}\n'
    + 'repeatability = s.get("workflow") == "frozen_tracking_repeatability"\n'
    + 'if repeatability and s.get("status") == "user_hold": s["_watcher_process"]["user_hold"] = True\n'
  )
  if include_plan_contract:
    probe += '''paired = s.get("workflow") == "single_factor_actor_mirror_pair"
engineering = s.get("workflow") == "command_coverage_prepared_start"
plan_path = state_path.with_name("plan_at_launch.json" if paired or engineering else "plan.json")
plan_bytes = plan_path.read_bytes()
plan = json.loads(plan_bytes)
if paired and (plan["schema"] != "4.1-preregistered-actor-mirror-off-on-v1"
               or pathlib.Path(plan["output"]) != state_path.parent):
    raise ValueError("Launch manifest is not bound to this mirror pair")
if engineering and (pathlib.Path(plan["output"]) != state_path.parent
                    or plan["candidate"] != s["candidate"] or plan["version"] != s["version"]
                    or plan["source_root"] != s["source_root"]):
    raise ValueError("Launch manifest is not bound to this engineering campaign")
if repeatability:
    contract = state_path.parent.parent / "goal_contract.json"
    parent = contract.parent / "campaign_4_1_mirror_pair" / "state.json"
    digest = hashlib.sha256(contract.read_bytes()).hexdigest()
    if (plan["schema"] != "him-frozen-tracking-repeatability-v1"
            or pathlib.Path(plan["output_dir"]) != state_path.parent
            or plan["source_root"] != s["source_root"]
            or plan["parent_state"] != s["parent_state"] or pathlib.Path(s["parent_state"]) != parent
            or plan["parent_result_sha256"] != s["parent_result_sha256"]
            or plan["immutable_inputs"][str(contract)] != digest):
        raise ValueError("Repeatability plan is not bound to this state and frozen goal contract")
    s["_watcher_plan_contract_sha256"] = digest
else:
    s["_watcher_plan_contract_sha256"] = plan["contract_sha256"]
s["_watcher_plan_sha256"] = hashlib.sha256(plan_bytes).hexdigest()
'''
  probe += "print(json.dumps(s))"
  result = run_clean_pg_command(
    [
      "ssh",
      "-o",
      "BatchMode=yes",
      "-o",
      "ConnectTimeout=15",
      "-o",
      "ServerAliveInterval=5",
      "-o",
      "ServerAliveCountMax=2",
      SERVER,
      "/opt/venv/bin/python -c " + shlex.quote(probe),
    ],
    timeout=30,
  )
  if result.returncode:
    raise RuntimeError(f"SSH state read exited {result.returncode}: {result.stderr[-300:]}")
  return json.loads(result.stdout)


def agy_event_key(config: dict[str, Any], events: list[str], remote: dict[str, Any]) -> str:
  """Return a stable SHA-256 digest identifying one remote run event batch."""
  identity = {
    "remote_state": config["remote_state"],
    "contract_sha256": config["contract_sha256"],
    "run_started": remote.get("started"),
    "events": list(events),
  }
  return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def verify_agy_conversation(
  agentapi: str | Path,
  conversation_id: str,
  workspace_root: str | Path,
  *,
  timeout: float = 20.0,
) -> dict[str, Any]:
  """Verify that the target AGY conversation exists and owns this workspace."""
  result = run_monitored_command(
    [str(agentapi), "get-conversation-metadata", conversation_id],
    timeout=timeout,
  )
  if result.returncode != 0:
    detail = (result.stderr or result.stdout or "").strip()
    raise RuntimeError(
      f"agentapi get-conversation-metadata exited {result.returncode}: {detail[-300:]}"
    )
  try:
    payload = json.loads(result.stdout)
  except json.JSONDecodeError as exc:
    raise RuntimeError(f"Invalid JSON from agentapi metadata query: {exc}") from exc
  if "error" in payload:
    raise RuntimeError(f"agentapi metadata error: {payload['error']}")
  try:
    metadata = payload["response"]["conversationMetadata"]["metadata"]
  except (KeyError, TypeError) as exc:
    raise RuntimeError("Missing conversationMetadata.metadata in agentapi response") from exc
  if metadata.get("rootConversationId") != conversation_id:
    raise RuntimeError(
      "AGY metadata rootConversationId does not match target conversation_id"
    )
  expected_uri = Path(workspace_root).resolve().as_uri()
  workspace_uris = metadata.get("workspaceUris") or []
  if expected_uri not in workspace_uris:
    raise RuntimeError(
      f"AGY conversation workspace {workspace_uris!r} does not include {expected_uri}"
    )
  return {
    "conversation_id": conversation_id,
    "workspace_uris": list(workspace_uris),
    "project_id": metadata.get("projectId"),
  }


def watch_stop_reason_agy(config: dict[str, Any]) -> str | None:
  """Return disarm reason if the campaign pointer moved or MANUAL_AGY_HOLD exists."""
  if not current_campaign_matches(config.get("current_campaign_pointer"), config["remote_state"]):
    return "disarmed_superseded"
  manual_hold = config.get("manual_hold")
  if manual_hold and Path(manual_hold).exists():
    return "disarmed_user_hold"
  return None


def build_agy_notification_text(
  config: dict[str, Any],
  events: list[str],
  remote: dict[str, Any],
  event_dir: Path,
  *,
  title: str = "HIM Blind Goal Event",
) -> str:
  """Format the structured Chinese wakeup payload for the owning AGY session."""
  receipt_path = event_dir / "continuation_observed.json"
  pointer_line = (
    f"活动流水线指针：{config['current_campaign_pointer']}（先核对此指针与远端状态是否一致）。\n"
    if config.get("current_campaign_pointer")
    else ""
  )
  addendum_line = (
    f"AGY 治理增补契约：{config['governance_addendum']}。\n"
    if config.get("governance_addendum")
    else ""
  )
  goal_doc_line = (
    f"人类可编辑主控 Goal：{config['goal_doc']}（每次决策与启动下一版前必须先读取此文件最新修改）。\n"
    if config.get("goal_doc")
    else ""
  )
  title_line = f"通知标题：{title}\n" if title and title != "HIM Blind Goal Event" else ""
  return (
    "[AGY 自动事件通知；不是新的用户指令]\n"
    "本通知来自盲走监督迁移后的本地只读事件唤醒器；等候期零模型轮询、零本地 GPU。\n"
    f"{title_line}"
    f"触发事件：{', '.join(events)}\n"
    f"远端状态：{SERVER}:{config['remote_state']}\n"
    f"远端阶段：{remote.get('status')} / {remote.get('stage')}（已完成更新：{remote.get('completed_updates')}）\n"
    f"{pointer_line}"
    f"{addendum_line}"
    f"{goal_doc_line}"
    f"本地事件证据目录：{event_dir}\n"
    f"续接观察回执路径：{receipt_path}\n"
    "接手守则：请先核实远端真实进程、锁文件与评测产物，禁止在未诊断前重复启动训练，严禁使用本地 GPU。"
  )


def deliver_agy_event(
  agentapi: str | Path,
  conversation_id: str,
  config: dict[str, Any],
  events: list[str],
  remote: dict[str, Any],
  event_dir: str | Path,
  *,
  send_via_agentapi: bool = True,
  title: str = "HIM Blind Goal Event",
) -> dict[str, Any]:
  """Persist event artifacts and notify the AGY session via agentapi and stdout."""
  resolved_dir = Path(event_dir).resolve()
  resolved_dir.mkdir(parents=True, exist_ok=True)
  text = build_agy_notification_text(config, events, remote, resolved_dir, title=title)
  write(
    resolved_dir / "event.json",
    {
      "events": list(events),
      "time": now(),
      "conversation_id": conversation_id,
      "title": title,
      "remote_state": remote,
      "continuation_observed": False,
    },
  )
  delivery: dict[str, Any] = {
    "conversation_id": conversation_id,
    "title": title,
    "send_via_agentapi": send_via_agentapi,
    "time": now(),
  }
  if send_via_agentapi:
    ls_env_path = config.get("ls_env_path")
    if ls_env_path and Path(ls_env_path).exists():
      try:
        ls_env = json.loads(Path(ls_env_path).read_text())
        for key, value in ls_env.items():
          if value:
            os.environ[key] = str(value)
      except (OSError, json.JSONDecodeError):
        pass
    try:
      result = run_monitored_command(
        [
          str(agentapi),
          "send-message",
          f"--title={title}",
          conversation_id,
          text,
        ],
        timeout=20,
      )
      delivery.update(
        returncode=result.returncode,
        stdout=result.stdout,
        stderr=result.stderr,
        ok=(result.returncode == 0),
      )
    except (OSError, subprocess.TimeoutExpired) as exc:
      delivery.update(
        returncode=None,
        stdout="",
        stderr=str(exc),
        ok=False,
      )
  else:
    delivery.update(returncode=None, stdout="", stderr="", skipped=True, ok=True)
  write(resolved_dir / "delivery.json", delivery)
  print(text, flush=True)
  return delivery


class _SequenceStateReader:
  """Deterministic remote-state sequence reader for offline replay tests."""

  def __init__(self, seq_path: Path) -> None:
    payload = json.loads(seq_path.read_text())
    if not isinstance(payload, list) or not payload:
      raise ValueError("--state-reader-json-seq must point to a non-empty JSON list")
    self._states: list[dict[str, Any]] = payload
    self._poll_index = 0

  def preflight_read(self) -> dict[str, Any]:
    return dict(self._states[0])

  def poll_read(self) -> dict[str, Any]:
    idx = min(self._poll_index, len(self._states) - 1)
    self._poll_index += 1
    return dict(self._states[idx])


def _validate_preflight_remote(
  remote: dict[str, Any],
  *,
  contract_sha256: str,
  event_policy: str,
  required_evaluation_seeds: list[int],
  handled: list[str],
) -> None:
  process = remote.get("_watcher_process", {})
  pending = set(
    selected_events(
      remote,
      event_policy,
      required_evaluation_seeds=required_evaluation_seeds,
    )
  ) - set(handled)
  if remote.get("_watcher_plan_contract_sha256") != contract_sha256:
    raise RuntimeError(
      "Remote launch plan contract_sha256 does not match frozen goal contract"
    )
  if (
    remote.get("status") != "running"
    or process.get("driver_exists") is not True
    or process.get("user_hold")
    or pending
    or not remote.get("started")
  ):
    raise RuntimeError(
      f"Cannot wait for an unhealthy or unassessed campaign (pending events: {sorted(pending)})"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  """Parse command-line options for the AGY goal watcher."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--remote-state", required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--conversation-id", default=DEFAULT_CONVERSATION_ID)
  parser.add_argument("--agentapi", default=DEFAULT_AGENTAPI)
  parser.add_argument("--current-campaign-pointer", type=Path, default=None)
  parser.add_argument("--frozen-contract", type=Path, default=DEFAULT_FROZEN_CONTRACT)
  parser.add_argument("--manual-hold", type=Path, default=DEFAULT_MANUAL_HOLD)
  parser.add_argument(
    "--governance-addendum",
    type=Path,
    default=DEFAULT_GOVERNANCE_ADDENDUM,
  )
  parser.add_argument("--goal-doc", type=Path, default=DEFAULT_GOAL_DOC)
  parser.add_argument(
    "--event-policy",
    choices=("all", "assessment-or-error"),
    default="assessment-or-error",
  )
  parser.add_argument("--required-evaluation-seed", type=int, action="append", default=[])
  parser.add_argument("--handled-event", action="append", default=[])
  parser.add_argument("--poll-seconds", type=int, default=60)
  parser.add_argument("--max-watch-hours", type=float, default=14.0)
  parser.add_argument("--preflight-only", action="store_true")
  parser.add_argument("--one-shot", action="store_true")
  parser.add_argument("--resume-if-armed", action="store_true")
  parser.add_argument("--no-agentapi-send", action="store_true")
  parser.add_argument("--notification-title", default="HIM Blind Goal Event")
  parser.add_argument("--state-reader-json-seq", type=Path, default=None)
  args = parser.parse_args(argv)
  if len(set(args.required_evaluation_seed)) != len(args.required_evaluation_seed):
    parser.error("Required evaluation seeds must not be duplicated")
  args.required_evaluation_seed.sort()
  if args.poll_seconds < 1:
    raise ValueError("Polling interval must be at least 1 second")
  if args.state_reader_json_seq is None and args.poll_seconds < 30:
    raise ValueError("Use at least a 30-second polling interval")
  return args


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  validate_remote_state_path(args.remote_state)
  contract_path = args.frozen_contract.resolve()
  if not contract_path.exists():
    raise FileNotFoundError(f"Frozen goal contract not found: {contract_path}")
  contract_sha256 = hashlib.sha256(contract_path.read_bytes()).hexdigest()

  pointer_path = (
    str(args.current_campaign_pointer.resolve())
    if args.current_campaign_pointer
    else None
  )
  if pointer_path is not None:
    pointer = json.loads(Path(pointer_path).read_text())
    if pointer.get("remote_state") != args.remote_state:
      raise RuntimeError("current_campaign.json remote_state does not match --remote-state")
    if (
      pointer.get("goal_contract_sha256")
      and pointer["goal_contract_sha256"] != contract_sha256
    ):
      raise RuntimeError("current_campaign.json goal_contract_sha256 mismatches frozen contract")

  conv_info = verify_agy_conversation(args.agentapi, args.conversation_id, ROOT)
  seq_reader = (
    _SequenceStateReader(args.state_reader_json_seq)
    if args.state_reader_json_seq is not None
    else None
  )
  remote = (
    seq_reader.preflight_read()
    if seq_reader is not None
    else read_remote_state_agy(args.remote_state, include_plan_contract=True)
  )
  handled = validate_handled_events(remote, args.handled_event) if args.handled_event else []
  _validate_preflight_remote(
    remote,
    contract_sha256=contract_sha256,
    event_policy=args.event_policy,
    required_evaluation_seeds=args.required_evaluation_seed,
    handled=handled,
  )

  ls_env_path = args.output_dir.resolve() / "agy_ls_env.json"
  config: dict[str, Any] = {
    "conversation_id": args.conversation_id,
    "agentapi": str(args.agentapi),
    "server": SERVER,
    "remote_state": args.remote_state,
    "frozen_contract": str(contract_path),
    "contract_sha256": contract_sha256,
    "current_campaign_pointer": pointer_path,
    "manual_hold": str(args.manual_hold.resolve()),
    "governance_addendum": (
      str(args.governance_addendum.resolve()) if args.governance_addendum else None
    ),
    "goal_doc": str(args.goal_doc.resolve()) if args.goal_doc else None,
    "ls_env_path": str(ls_env_path),
    "event_policy": args.event_policy,
    "required_evaluation_seeds": args.required_evaluation_seed,
    "poll_seconds": args.poll_seconds,
    "max_watch_hours": args.max_watch_hours,
    "one_shot": args.one_shot,
    "send_via_agentapi": not args.no_agentapi_send,
    "notification_title": args.notification_title,
    "armed_at": now(),
    "run_started": remote["started"],
    "run_plan_sha256": remote.get("_watcher_plan_sha256"),
    "verified_conversation": conv_info,
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
  }
  if (reason := watch_stop_reason_agy(config)) is not None:
    raise RuntimeError(f"Cannot arm watcher: {reason}")

  args.output_dir.mkdir(parents=True, exist_ok=True)
  ls_env_payload = {key: os.environ[key] for key in _LS_ENV_KEYS if os.environ.get(key)}
  write(ls_env_path, ls_env_payload)
  if args.preflight_only:
    write(args.output_dir / "preflight.json", config)
    print(json.dumps(config, indent=2, ensure_ascii=False))
    return 0

  state_path = args.output_dir / "watcher_state.json"
  if state_path.exists():
    if not args.resume_if_armed:
      raise FileExistsError("An existing watcher state must be inspected, not overwritten")
    existing_state = json.loads(state_path.read_text())
    if existing_state.get("status") != "armed":
      raise RuntimeError(
        f"Cannot resume watcher with non-armed status: {existing_state.get('status')!r}"
      )
    config_path = args.output_dir / "config.json"
    if config_path.exists():
      existing_cfg = json.loads(config_path.read_text())
      if (
        existing_cfg.get("remote_state") != args.remote_state
        or existing_cfg.get("conversation_id") != args.conversation_id
      ):
        raise RuntimeError("Existing armed watcher belongs to another run or conversation")
      if existing_cfg.get("armed_at"):
        config["armed_at"] = existing_cfg["armed_at"]
    merged_seen = list(dict.fromkeys([*existing_state.get("seen", []), *handled]))
    state: dict[str, Any] = {
      "status": "armed",
      "pid": os.getpid(),
      "conversation_id": args.conversation_id,
      "seen": merged_seen,
      "started": existing_state.get("started", now()),
      "last_poll": now(),
      "remote_status": remote["status"],
      "remote_stage": remote.get("stage"),
      "connection_errors": 0,
      "recoveries": [
        *existing_state.get("recoveries", []),
        {
          "time": now(),
          "previous_pid": existing_state.get("pid"),
          "previous_last_poll": existing_state.get("last_poll"),
        },
      ],
    }
    if "explicitly_handled_at_arm" in existing_state:
      state["explicitly_handled_at_arm"] = existing_state["explicitly_handled_at_arm"]
  else:
    state = {
      "status": "armed",
      "pid": os.getpid(),
      "conversation_id": args.conversation_id,
      "seen": list(handled),
      "started": now(),
      "last_poll": now(),
      "remote_status": remote["status"],
      "remote_stage": remote.get("stage"),
      "connection_errors": 0,
    }
    if handled:
      state["explicitly_handled_at_arm"] = {"events": list(handled), "time": now()}
  write(args.output_dir / "config.json", config)
  write(state_path, state)
  print(f"{now()} AGY watcher armed (no LLM polling, no local GPU)", flush=True)

  watch_deadline = (
    datetime.fromisoformat(config["armed_at"]).timestamp() + config["max_watch_hours"] * 3600
  )
  while True:
    if time.time() > watch_deadline:
      state.update(status="disarmed_watch_budget", finished=now())
      write(state_path, state)
      return 0
    if (reason := watch_stop_reason_agy(config)) is not None:
      state.update(status=reason, finished=now())
      write(state_path, state)
      return 0
    try:
      remote = (
        seq_reader.poll_read()
        if seq_reader is not None
        else read_remote_state_agy(args.remote_state)
      )
      if config.get("run_started") and remote.get("started") != config["run_started"]:
        state.update(status="disarmed_superseded_run", finished=now())
        write(state_path, state)
        return 0
      state["connection_errors"] = 0
      events = [
        event
        for event in selected_events(
          remote,
          args.event_policy,
          required_evaluation_seeds=args.required_evaluation_seed,
        )
        if event not in state["seen"]
      ]
      state.update(
        last_poll=now(),
        remote_status=remote["status"],
        remote_stage=remote.get("stage"),
      )
      if remote["status"] in ("paused_user", "stopped_user") or remote.get(
        "_watcher_process", {}
      ).get("user_hold"):
        state.update(status="disarmed_user_hold", finished=now())
        write(state_path, state)
        return 0
      if events:
        if (reason := watch_stop_reason_agy(config)) is not None:
          state.update(status=reason, finished=now())
          write(state_path, state)
          return 0
        event_dir = args.output_dir / ("wake_" + agy_event_key(config, events, remote)[:20])
        delivery = deliver_agy_event(
          args.agentapi,
          args.conversation_id,
          config,
          events,
          remote,
          event_dir,
          send_via_agentapi=not args.no_agentapi_send,
          title=args.notification_title,
        )
        state["seen"] += events
        state.update(
          status="armed",
          last_resume=now(),
          last_delivered_events=events,
          last_event_dir=str(event_dir),
          last_delivery_ok=delivery.get("ok"),
          continuation_observed=False,
        )
        if remote["status"] in TERMINAL or "cycle_driver_missing" in events or args.one_shot:
          terminal = remote["status"] in TERMINAL or "cycle_driver_missing" in events
          state.update(
            status="delivered_terminal_event" if terminal else "delivered_one_shot_event",
            finished=now(),
          )
          write(state_path, state)
          return 0
      write(state_path, state)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
      state["connection_errors"] += 1
      state.update(last_error=str(error), last_error_time=now())
      write(state_path, state)
      print(f"{now()} monitor error (not a training restart): {error}", flush=True)
    time.sleep(args.poll_seconds)


if __name__ == "__main__":
  raise SystemExit(main())
