"""Unit and E2E replay tests for scripts/watch_lp_acrl_goal_agy.py."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

import scripts.watch_lp_acrl_goal_agy as agy_watcher


def _mock_metadata_payload(
  conversation_id: str = agy_watcher.DEFAULT_CONVERSATION_ID,
  workspace_uri: str | None = None,
) -> dict:
  if workspace_uri is None:
    workspace_uri = agy_watcher.ROOT.resolve().as_uri()
  return {
    "response": {
      "conversationMetadata": {
        "metadata": {
          "rootConversationId": conversation_id,
          "workspaceUris": [workspace_uri],
          "projectId": "proj-123",
        }
      }
    }
  }


def test_cuda_visible_devices_forced_empty():
  assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""


def test_verify_agy_conversation_match_and_mismatch(monkeypatch):
  def fake_cmd_ok(cmd, *, timeout):
    assert cmd[1:] == ["get-conversation-metadata", "conv-1"]
    return subprocess.CompletedProcess(
      cmd, 0, json.dumps(_mock_metadata_payload("conv-1")), ""
    )

  monkeypatch.setattr(agy_watcher, "run_monitored_command", fake_cmd_ok)
  info = agy_watcher.verify_agy_conversation("agentapi", "conv-1", agy_watcher.ROOT)
  assert info["conversation_id"] == "conv-1"
  assert agy_watcher.ROOT.resolve().as_uri() in info["workspace_uris"]

  def fake_cmd_wrong_conv(cmd, *, timeout):
    return subprocess.CompletedProcess(
      cmd, 0, json.dumps(_mock_metadata_payload("other-conv")), ""
    )

  monkeypatch.setattr(agy_watcher, "run_monitored_command", fake_cmd_wrong_conv)
  with pytest.raises(RuntimeError, match="rootConversationId"):
    agy_watcher.verify_agy_conversation("agentapi", "conv-1", agy_watcher.ROOT)

  def fake_cmd_wrong_ws(cmd, *, timeout):
    return subprocess.CompletedProcess(
      cmd,
      0,
      json.dumps(_mock_metadata_payload("conv-1", "file:///tmp/wrong-repo")),
      "",
    )

  monkeypatch.setattr(agy_watcher, "run_monitored_command", fake_cmd_wrong_ws)
  with pytest.raises(RuntimeError, match="workspace"):
    agy_watcher.verify_agy_conversation("agentapi", "conv-1", agy_watcher.ROOT)

  def fake_cmd_error(cmd, *, timeout):
    return subprocess.CompletedProcess(
      cmd, 0, json.dumps({"error": "ANTIGRAVITY_LS_ADDRESS is not set"}), ""
    )

  monkeypatch.setattr(agy_watcher, "run_monitored_command", fake_cmd_error)
  with pytest.raises(RuntimeError, match="metadata error"):
    agy_watcher.verify_agy_conversation("agentapi", "conv-1", agy_watcher.ROOT)


def test_event_filtering_requires_dual_seed_or_fault():
  seeds = (20261010, 20261110)
  ckpt_sha = "a" * 64
  base = {
    "status": "running",
    "stage": "train_2001",
    "completed_updates": 0,
    "stages": [],
    "_watcher_process": {"driver_pid": 123, "driver_exists": True, "user_hold": False},
  }
  assert agy_watcher.selected_events(base, "assessment-or-error", required_evaluation_seeds=seeds) == []

  train_done = {**base, "completed_updates": 2001}
  assert agy_watcher.selected_events(train_done, "assessment-or-error", required_evaluation_seeds=seeds) == []

  one_seed = {
    **train_done,
    "stages": [
      {
        "completed_updates": 2001,
        "assessment": {
          "evaluation_seed": 20261010,
          "total_trials": 9216,
          "verified_artifact_count": 1,
          "checkpoint": {"sha256": ckpt_sha},
        },
      }
    ],
  }
  assert agy_watcher.selected_events(one_seed, "assessment-or-error", required_evaluation_seeds=seeds) == []

  dual_seed = {
    **train_done,
    "stages": [
      {
        "completed_updates": 2001,
        "assessment": {
          "evaluation_seed": 20261010,
          "total_trials": 9216,
          "verified_artifact_count": 1,
          "checkpoint": {"sha256": ckpt_sha},
        },
        "second_evaluation_seed": {
          "evaluation_seed": 20261110,
          "total_trials": 9216,
          "verified_artifact_count": 1,
          "checkpoint": {"sha256": ckpt_sha},
        },
      }
    ],
  }
  assert agy_watcher.selected_events(dual_seed, "assessment-or-error", required_evaluation_seeds=seeds) == [
    "evaluation_complete:2001"
  ]

  needs_diag = {**base, "status": "needs_diagnosis"}
  assert agy_watcher.selected_events(needs_diag, "assessment-or-error", required_evaluation_seeds=seeds) == [
    "cycle_needs_diagnosis"
  ]
  failed = {**base, "status": "failed"}
  assert agy_watcher.selected_events(failed, "assessment-or-error", required_evaluation_seeds=seeds) == [
    "cycle_failed"
  ]
  missing_driver = {
    **base,
    "_watcher_process": {"driver_pid": 123, "driver_exists": False, "user_hold": False},
  }
  assert agy_watcher.selected_events(missing_driver, "assessment-or-error", required_evaluation_seeds=seeds) == [
    "cycle_driver_missing"
  ]


def test_disarm_on_manual_hold_and_pointer_change(tmp_path):
  pointer = tmp_path / "current_campaign.json"
  remote_state = "/XYFS02/HDD_POOL/sysu_pww/sysu_pww_2/jxchen/himloco/artifacts/experiment/blind_locomotion_v2/2026-11-10/campaign_5_16/state.json"
  pointer.write_text(json.dumps({"remote_state": remote_state}))
  hold = tmp_path / "MANUAL_AGY_HOLD"
  cfg = {
    "remote_state": remote_state,
    "current_campaign_pointer": str(pointer),
    "manual_hold": str(hold),
  }
  assert agy_watcher.watch_stop_reason_agy(cfg) is None

  hold.write_text("paused\n")
  assert agy_watcher.watch_stop_reason_agy(cfg) == "disarmed_user_hold"
  hold.unlink()

  pointer.write_text(json.dumps({"remote_state": remote_state + ".next"}))
  assert agy_watcher.watch_stop_reason_agy(cfg) == "disarmed_superseded"


def test_e2e_sequence_replay_and_agentapi_delivery(monkeypatch, tmp_path, capsys):
  contract = tmp_path / "goal_contract.json"
  contract.write_bytes(b'{"schema":"test"}\n')
  contract_sha = hashlib.sha256(contract.read_bytes()).hexdigest()

  remote_state = (
    "/XYFS02/HDD_POOL/sysu_pww/sysu_pww_2/jxchen/himloco/artifacts/experiment/"
    "blind_locomotion_v2/2026-11-10/campaign_5_16_test/state.json"
  )
  pointer = tmp_path / "current_campaign.json"
  pointer.write_text(
    json.dumps({"remote_state": remote_state, "goal_contract_sha256": contract_sha})
  )
  hold = tmp_path / "MANUAL_AGY_HOLD"
  addendum = tmp_path / "agy_governance_addendum_v1.json"
  addendum.write_text("{}\n")

  ckpt_sha = "b" * 64
  seq_file = tmp_path / "seq.json"
  seq_file.write_text(
    json.dumps(
      [
        {
          "status": "running",
          "stage": "train_2001",
          "started": "2026-11-17T02:57:10-05:00",
          "completed_updates": 0,
          "stages": [],
          "_watcher_process": {
            "driver_pid": 2822605,
            "driver_exists": True,
            "user_hold": False,
          },
          "_watcher_plan_contract_sha256": contract_sha,
          "_watcher_plan_sha256": "c" * 64,
        },
        {
          "status": "needs_diagnosis",
          "stage": "complete_2001",
          "started": "2026-11-17T02:57:10-05:00",
          "completed_updates": 2001,
          "stages": [
            {
              "completed_updates": 2001,
              "assessment": {
                "evaluation_seed": 20261010,
                "total_trials": 9216,
                "verified_artifact_count": 1,
                "checkpoint": {"sha256": ckpt_sha},
              },
              "second_evaluation_seed": {
                "evaluation_seed": 20261110,
                "total_trials": 9216,
                "verified_artifact_count": 1,
                "checkpoint": {"sha256": ckpt_sha},
              },
            }
          ],
          "_watcher_process": {
            "driver_pid": 2822605,
            "driver_exists": False,
            "user_hold": False,
          },
        },
      ]
    )
  )

  sent_calls = []

  def fake_cmd(cmd, *, timeout):
    if cmd[1] == "get-conversation-metadata":
      return subprocess.CompletedProcess(
        cmd, 0, json.dumps(_mock_metadata_payload()), ""
      )
    if cmd[1] == "send-message":
      sent_calls.append(cmd)
      return subprocess.CompletedProcess(cmd, 0, '{"ok":true}', "")
    raise AssertionError(f"Unexpected command: {cmd}")

  monkeypatch.setattr(agy_watcher, "run_monitored_command", fake_cmd)
  monkeypatch.setattr(agy_watcher.time, "sleep", lambda _s: None)

  out_dir = tmp_path / "watcher_out"
  rc = agy_watcher.main(
    [
      "--remote-state",
      remote_state,
      "--output-dir",
      str(out_dir),
      "--current-campaign-pointer",
      str(pointer),
      "--frozen-contract",
      str(contract),
      "--manual-hold",
      str(hold),
      "--governance-addendum",
      str(addendum),
      "--required-evaluation-seed",
      "20261010",
      "--required-evaluation-seed",
      "20261110",
      "--poll-seconds",
      "1",
      "--one-shot",
      "--state-reader-json-seq",
      str(seq_file),
    ]
  )
  assert rc == 0
  captured = capsys.readouterr().out
  assert "[AGY 自动事件通知；不是新的用户指令]" in captured
  assert "evaluation_complete:2001" in captured
  assert "cycle_needs_diagnosis" in captured
  assert len(sent_calls) == 1
  assert sent_calls[0][2] == "--title=HIM Blind Goal Event"
  assert sent_calls[0][3] == agy_watcher.DEFAULT_CONVERSATION_ID

  watcher_state = json.loads((out_dir / "watcher_state.json").read_text())
  assert watcher_state["status"] == "delivered_terminal_event"
  assert watcher_state["last_delivery_ok"] is True
  assert watcher_state["last_delivered_events"] == [
    "evaluation_complete:2001",
    "cycle_needs_diagnosis",
  ]
  event_dir = Path(watcher_state["last_event_dir"])
  assert (event_dir / "event.json").exists()
  delivery = json.loads((event_dir / "delivery.json").read_text())
  assert delivery["returncode"] == 0
  assert delivery["ok"] is True


def test_run_clean_pg_command_reaps_process_group(tmp_path):
  import time

  pid_file = tmp_path / "bg.pid"
  res = agy_watcher.run_clean_pg_command(
    [
      "bash",
      "-c",
      f"sleep 30 >/dev/null 2>&1 & echo $! > {str(pid_file)!r}; echo DONE",
    ],
    timeout=5,
  )
  assert res.returncode == 0
  assert res.stdout.strip() == "DONE"
  bg_pid = int(pid_file.read_text().strip())
  deadline = time.monotonic() + 2.0
  alive = True
  while time.monotonic() < deadline:
    try:
      os.kill(bg_pid, 0)
      time.sleep(0.05)
    except ProcessLookupError:
      alive = False
      break
  assert not alive, f"Background child {bg_pid} survived run_clean_pg_command"


def test_resume_if_armed_preserves_seen_and_updates_pid(monkeypatch, tmp_path):
  contract = tmp_path / "goal_contract.json"
  contract.write_bytes(b'{"schema":"test"}\n')
  contract_sha = hashlib.sha256(contract.read_bytes()).hexdigest()
  remote_state = (
    "/XYFS02/HDD_POOL/sysu_pww/sysu_pww_2/jxchen/himloco/artifacts/experiment/"
    "blind_locomotion_v2/2026-11-10/campaign_5_16_test/state.json"
  )
  pointer = tmp_path / "current_campaign.json"
  pointer.write_text(
    json.dumps({"remote_state": remote_state, "goal_contract_sha256": contract_sha})
  )
  hold = tmp_path / "MANUAL_AGY_HOLD"
  goal_doc = tmp_path / "GOAL.md"
  goal_doc.write_text("# GOAL\n")

  out_dir = tmp_path / "watcher_out"
  out_dir.mkdir(parents=True)
  (out_dir / "config.json").write_text(
    json.dumps(
      {
        "remote_state": remote_state,
        "conversation_id": agy_watcher.DEFAULT_CONVERSATION_ID,
        "armed_at": "2026-11-17T08:52:39.008190-05:00",
      }
    )
  )
  (out_dir / "watcher_state.json").write_text(
    json.dumps(
      {
        "status": "armed",
        "pid": 999999,
        "conversation_id": agy_watcher.DEFAULT_CONVERSATION_ID,
        "seen": ["evaluation_complete:1001"],
        "started": "2026-11-17T08:52:39.008190-05:00",
        "last_poll": "2026-11-17T09:20:52.657779-05:00",
        "remote_status": "running",
        "remote_stage": "train_2001",
        "connection_errors": 2,
      }
    )
  )

  seq_file = tmp_path / "seq.json"
  seq_file.write_text(
    json.dumps(
      [
        {
          "status": "running",
          "stage": "train_2001",
          "started": "2026-11-17T02:57:10-05:00",
          "completed_updates": 0,
          "stages": [],
          "_watcher_process": {
            "driver_pid": 2822605,
            "driver_exists": True,
            "user_hold": False,
          },
          "_watcher_plan_contract_sha256": contract_sha,
          "_watcher_plan_sha256": "c" * 64,
        },
        {
          "status": "needs_diagnosis",
          "stage": "complete_2001",
          "started": "2026-11-17T02:57:10-05:00",
          "completed_updates": 2001,
          "stages": [],
          "_watcher_process": {
            "driver_pid": 2822605,
            "driver_exists": False,
            "user_hold": False,
          },
        },
      ]
    )
  )

  captured_msg = []

  def fake_cmd(cmd, *, timeout):
    if cmd[1] == "get-conversation-metadata":
      return subprocess.CompletedProcess(cmd, 0, json.dumps(_mock_metadata_payload()), "")
    if cmd[1] == "send-message":
      captured_msg.append(cmd[4])
      return subprocess.CompletedProcess(cmd, 0, '{"ok":true}', "")
    raise AssertionError(f"Unexpected command: {cmd}")

  monkeypatch.setattr(agy_watcher, "run_monitored_command", fake_cmd)
  monkeypatch.setattr(agy_watcher.time, "sleep", lambda _s: None)
  monkeypatch.setenv("ANTIGRAVITY_LS_ADDRESS", "localhost:12345")
  monkeypatch.setenv("ANTIGRAVITY_CSRF_TOKEN", "tok-test")

  rc = agy_watcher.main(
    [
      "--remote-state",
      remote_state,
      "--output-dir",
      str(out_dir),
      "--current-campaign-pointer",
      str(pointer),
      "--frozen-contract",
      str(contract),
      "--manual-hold",
      str(hold),
      "--goal-doc",
      str(goal_doc),
      "--poll-seconds",
      "1",
      "--one-shot",
      "--resume-if-armed",
      "--state-reader-json-seq",
      str(seq_file),
    ]
  )
  assert rc == 0
  state = json.loads((out_dir / "watcher_state.json").read_text())
  assert state["pid"] == os.getpid()
  assert state["started"] == "2026-11-17T08:52:39.008190-05:00"
  assert "evaluation_complete:1001" in state["seen"]
  assert "cycle_needs_diagnosis" in state["seen"]
  assert len(state["recoveries"]) == 1
  assert state["recoveries"][0]["previous_pid"] == 999999
  ls_env = json.loads((out_dir / "agy_ls_env.json").read_text())
  assert ls_env["ANTIGRAVITY_LS_ADDRESS"] == "localhost:12345"
  assert ls_env["ANTIGRAVITY_CSRF_TOKEN"] == "tok-test"
  assert str(goal_doc.resolve()) in captured_msg[0]
