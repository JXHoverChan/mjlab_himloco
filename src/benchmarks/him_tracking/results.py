"""Raw trial storage and terrain/mode/range tables; no diagnostic score."""

import json
import math
from contextlib import closing
from html import escape
from itertools import groupby
from pathlib import Path
import sqlite3

import numpy as np

from src.benchmarks.blind_loco.policy import sha_file
from src.benchmarks.blind_loco.report import write_csv, write_json

from . import epte_results

from .protocol import (Condition, command_sha, contract_sha,
                       execution_sha, test_plan)


SCHEMA = """
CREATE TABLE trials (
  condition TEXT NOT NULL, repeat INTEGER NOT NULL, test INTEGER NOT NULL,
  level INTEGER NOT NULL, terrain TEXT NOT NULL,
  initial_sha TEXT NOT NULL, command_sha TEXT NOT NULL,
  cmd_vx REAL NOT NULL, cmd_vy REAL NOT NULL, cmd_yaw REAL NOT NULL,
  linear_error REAL, angular_error REAL, samples INTEGER NOT NULL,
  survival INTEGER NOT NULL, failure TEXT NOT NULL, end_time_s REAL NOT NULL,
  PRIMARY KEY (condition, repeat, test)
);
"""
FIELDS = ("condition", "repeat", "test", "level", "terrain", "initial_sha", "command_sha",
          "cmd_vx", "cmd_vy", "cmd_yaw", "linear_error", "angular_error", "samples",
          "survival", "failure", "end_time_s")
TERRAIN_LABELS = {"slopes": "Slopes", "rough_slopes": "Rough Slopes", "stairs": "Stairs",
                  "discrete_obstacles": "Discrete Obstacles"}
TERRAIN_CHINESE = {"slopes": "坡地", "rough_slopes": "粗糙坡地", "stairs": "楼梯",
                   "discrete_obstacles": "离散障碍"}
MODE_CHINESE = {"linear": "纯线速度", "angular": "纯角速度", "combined": "组合运动"}


def open_results(path):
  connection = sqlite3.connect(path, uri=isinstance(path, str) and path.startswith("file:"))
  connection.row_factory = sqlite3.Row
  return connection


def store(connection, rows):
  with connection:
    connection.executemany(f"INSERT INTO trials VALUES ({','.join('?' for _ in FIELDS)})",
                           [tuple(row[field] for field in FIELDS) for row in rows])
  epte_results.store(connection, rows)


def table_rows(connection, protocol, level=None):
  rows = []
  for entry in protocol["conditions"]:
    condition = Condition(entry["terrain_type"], entry["velocity_type"], entry["range_scale"])
    where = "condition = ?" + (" AND level = ?" if level is not None else "")
    args = (condition.name,) if level is None else (condition.name, level)
    for metric in condition.metrics:
      data = dict(connection.execute(
        f"SELECT COUNT(*) trials, COUNT({metric}) measured_trials, AVG({metric}) error, "
        f"AVG(survival) survival, AVG(samples) mean_samples FROM trials WHERE {where}", args).fetchone())
      means = [r[0] for r in connection.execute(
        f"SELECT AVG({metric}) FROM trials WHERE {where} GROUP BY repeat ORDER BY repeat", args) if r[0] is not None]
      data.update(condition=condition.name, terrain_type=condition.terrain_type,
                  velocity_type=condition.velocity_type, range_scale=condition.range_scale,
                  metric=metric, unit="m/s" if metric == "linear_error" else "rad/s",
                  repeat_std=float(np.std(means, ddof=1)) if len(means) > 1 else None,
                  repeat_means=means, coverage=(data.pop("mean_samples") or 0)/(protocol["measurement_s"]/protocol["control_dt_s"]))
      if level is not None:
        data["level"] = level
      rows.append(data)
  return rows


def value(number):
  return "N/A" if number is None else f"{number:.4f}"


def display_table(rows, labels, comparison=None):
  columns = " | ".join(labels)
  lines = [f"| Terrain Types | Velocity Types | Ranges | {columns} |",
           "|---|---|---|" + "---:|"*len(labels)]
  for i, row in enumerate(rows):
    scale = row["range_scale"]
    # The table's linear label denotes vx. The full vy range is recorded below.
    bounds = f"[-{scale}, {scale}] {row['unit']}"
    cells = [value(row["error"])] if comparison is None else [
      value(row["error"]), value(comparison[i]["error"]),
      value(None if row["error"] is None or comparison[i]["error"] is None
            else comparison[i]["error"]-row["error"])]
    lines.append(f"| {TERRAIN_LABELS[row['terrain_type']]} | {row['velocity_type'].title()} | {bounds} | "
                 + " | ".join(cells) + " |")
  return lines


def write_html_table(output, rows, labels, description, comparison=None):
  """A grouped terrain/mode table, with no diagnostic score or hidden filtering."""
  header = "".join(f"<th>{escape(label)}</th>" for label in labels)
  html = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'>",
          "<meta name='viewport' content='width=device-width, initial-scale=1'>",
          "<title>HIM 地形速度跟踪评测</title><style>",
          "body{font:15px/1.6 system-ui,sans-serif;margin:32px auto;padding:0 24px;max-width:1300px;color:#19232c}",
          "table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}",
          "th,td{border:1px solid #cbd3d9;padding:8px 12px;text-align:right}",
          "th{background:#eaf0f5}td:first-child{text-align:left}.terrain{font-weight:600;background:#f4f7f9}",
          ".mode{text-align:left}.numeric{white-space:nowrap}small{color:#52616c}",
          ".table{overflow-x:auto}h1{font-size:24px}p{max-width:1000px}",
          "</style><h1>按地形、速度类型和指令范围的平均跟踪误差</h1>",
          f"<p>{escape(description)}</p>",
          "<div class='table'><table><thead><tr><th>地形类型</th><th>速度类型</th><th>误差指标</th>"
          f"<th>范围</th>{header}<th>存活率</th><th>测量覆盖率</th></tr></thead><tbody>"]
  position = 0
  for kind, entries in groupby(rows, key=lambda row: row["terrain_type"]):
    terrain_rows = list(entries)
    terrain_written = False
    for mode, mode_entries in groupby(terrain_rows, key=lambda row: row["velocity_type"]):
      mode_rows = list(mode_entries)
      for index, row in enumerate(mode_rows):
        html.append("<tr>")
        if not terrain_written:
          html.append(f"<td class='terrain' rowspan='{len(terrain_rows)}'>{TERRAIN_CHINESE[kind]}"
                      f"<br><small>{TERRAIN_LABELS[kind]}</small></td>")
          terrain_written = True
        if index == 0:
          html.append(f"<td class='mode' rowspan='{len(mode_rows)}'>{MODE_CHINESE[mode]}"
                      f"<br><small>{mode.title()}</small></td>")
        metric = "线速度" if row["metric"] == "linear_error" else "角速度"
        scale = row["range_scale"]
        html.append(f"<td>{metric}</td><td class='numeric'>[-{scale}, {scale}] {row['unit']}</td>")
        if comparison is None:
          deviation = "" if row["repeat_std"] is None else f" ± {value(row['repeat_std'])}"
          html.append(f"<td class='numeric'>{value(row['error'])}{deviation}</td>")
          html.append(f"<td>{row['survival']:.2%}</td><td>{row['coverage']:.2%}</td>")
        else:
          other = comparison[position]
          difference = None if row["error"] is None or other["error"] is None else other["error"]-row["error"]
          html.extend(f"<td class='numeric'>{value(number)}</td>"
                      for number in (row["error"], other["error"], difference))
          html.append(f"<td>{row['survival']:.2%} → {other['survival']:.2%}</td>"
                      f"<td>{row['coverage']:.2%} → {other['coverage']:.2%}</td>")
        html.append("</tr>")
        position += 1
  html += ["</tbody></table></div>",
           "<p>线速度范围栏指 vx，vy 始终为 [-1,1] m/s。组合运动的两种误差来自同一批回合。"
           "误差越小越好；失败前的有限样本保留，缺失数据不补零。存活率和覆盖率须同时审视。</p>",
           "<p>± 表示各轮评测均值的样本标准差，不是训练种子的差异。完整条件及逐回合数据见 "
           "<code>protocol.json</code>、<code>trials.sqlite</code>。</p></html>"]
  (output/"tracking_table.html").write_text("\n".join(html)+"\n")


def create_report(output, connection, manifest):
  protocol = manifest["protocol"]
  rows = table_rows(connection, protocol)
  detail = [row for level in protocol["levels"] for row in table_rows(connection, protocol, level)]
  write_json(output/"tracking_table.json", rows)
  write_csv(output/"tracking_table.csv", rows)
  write_csv(output/"level_details.csv", detail)
  label = manifest["label"]
  description = (f"{label}；每工况 {protocol['tests_per_condition']} 个测试 × "
                 f"{protocol['trials_per_test']} 次试验，共 {manifest['trials']} 回合。"
                 "等级 1—4 各占 25%。Go2 / mjlab 内部自比较。")
  write_html_table(output, rows, [label+"（平均 ± 轮间标准差）"], description)
  lines = ["# HIM 风格速度跟踪评测", "",
           f"权重：`{manifest['checkpoint']['path']}`。协议：`{protocol['version']}`。",
           f"每工况 {protocol['tests_per_condition']} 个测试 × {protocol['trials_per_test']} 次试验；"
           f"地形等级 1、2、3、4 各占 25%。共 {len(protocol['conditions'])} 工况、{manifest['trials']} 回合。",
           "这是 Go2/mjlab 内部自比较，不是 Aliengo/Isaac Gym 原论文数值复现。", "",
           "## 平均跟踪误差（越小越好）", ""]
  lines += display_table(rows, [label])
  lines += ["", "范围栏的线速度范围指 vx；vy 始终为 [-1,1] m/s。纯线速度将 yaw 置零，"
            "纯角速度将 vx、vy 置零。Combined 的线速度、角速度来自同一批回合，分两行显示。",
            "误差为每个回合内的二维速度差范数/角速度差绝对值的时间均值，再对回合等权平均，"
            "不是 RMSE、指数奖励或合并 XY/yaw 的总分。", "",
            "## 有效数据与失败（必须同时看）", "",
            "| 工况 | 总回合 | 有误差数据 | 存活率 | 测量覆盖率 | 评测轮间标准差 |",
            "|---|---:|---:|---:|---:|---:|"]
  for row in rows:
    lines.append(f"| {row['condition']}/{row['metric']} | {row['trials']} | {row['measured_trials']} | "
                 f"{row['survival']:.2%} | {row['coverage']:.2%} | {value(row['repeat_std'])} |")
  lines += ["", "失败回合保留失败前的有限样本；失败后及重置后样本不计。存活率低/覆盖率低时，"
            "不能仅凭较小的平均误差宣布策略更好。没有测量样本的回合保留为缺失，不补零。",
            "标准差来自评测重复，不代表不同训练种子的差异。", "",
            "## 论文明确条件与本地条件", "",
            "论文明确的条件：四类地形、三种速度类型、均匀指令采样、对应范围、等级 1..4 等比例、"
            "范数误差和 4096×5 试验数量。", ""]
  lines += [f"- {item}" for item in protocol["local_choices_or_deviations"]]
  lines += ["", f"本地主协议：{protocol['settle_s']:g} 秒零指令初始化 + "
            f"{protocol['measurement_s']:g} 秒固定指令测量（包括加速）；无课程学习、奖励、"
            "外力、观测噪声及动力学随机化。`protocol.json` 是完整条件定义。",
            "原始回合数据在 `trials.sqlite`；主表在 `tracking_table.csv/json/html`；"
            "等级分表在 `level_details.csv`。", ""]
  lines += [epte_results.write_report(output, connection)]
  (output/"report.md").write_text("\n".join(lines))
  return rows


def verify_run(directory):
  directory = Path(directory).resolve()
  manifest = json.loads((directory/"manifest.json").read_text())
  protocol = manifest["protocol"]
  if manifest["status"] != "complete" or manifest["policy_unchanged"] is not True:
    raise ValueError("Only completed runs with unchanged policy can be verified")
  if contract_sha(protocol) != manifest["protocol_sha256"]:
    raise ValueError("Protocol digest mismatch")
  if json.loads((directory/"protocol.json").read_text()) != protocol:
    raise ValueError("Protocol artifact differs")
  hashes = json.loads((directory/"artifact_manifest.json").read_text())
  required = {"manifest.json", "protocol.json", "trials.sqlite", "tracking_table.json", "tracking_table.csv"}
  if not required <= hashes.keys():
    raise ValueError("Required artifacts missing from digest manifest")
  for name, sha in hashes.items():
    if Path(name).is_absolute() or ".." in Path(name).parts:
      raise ValueError("Invalid artifact path")
    if sha_file(directory/name) != sha:
      raise ValueError(f"Artifact digest mismatch: {name}")
  snapshot = manifest["software"]
  for relative, sha in snapshot["source_sha256"].items() | snapshot["robot_asset_sha256"].items():
    archived = "source_snapshot/"+relative
    if hashes.get(archived) != sha:
      raise ValueError(f"Source snapshot differs from recorded source: {relative}")
  if hashes.get("agent_config.yaml") != manifest["checkpoint"]["agent_config_sha256"]:
    raise ValueError("Archived actor/encoder configuration differs")
  if execution_sha(snapshot, manifest["batch_size"]) != manifest["execution_sha256"]:
    raise ValueError("Execution contract digest mismatch")
  if sha_file(Path(manifest["checkpoint"]["path"])) != manifest["checkpoint"]["sha256"]:
    raise ValueError("Checkpoint digest mismatch")
  with closing(open_results(f"file:{directory/'trials.sqlite'}?mode=ro")) as db:
    planned = protocol["tests_per_condition"]*protocol["trials_per_test"]*len(protocol["conditions"])
    if db.execute("SELECT COUNT(*) FROM trials").fetchone()[0] != planned or manifest["trials"] != planned:
      raise ValueError("Incomplete trial catalog")
    names = {entry["name"] for entry in protocol["conditions"]}
    actual = {r[0] for r in db.execute("SELECT DISTINCT condition FROM trials")}
    if actual != names:
      raise ValueError("Unexpected condition catalog")
    plans = {}
    entries = {entry["name"]: Condition(entry["terrain_type"], entry["velocity_type"], entry["range_scale"])
               for entry in protocol["conditions"]}
    horizon = round(protocol["measurement_s"]/protocol["control_dt_s"])
    for row in db.execute("SELECT * FROM trials ORDER BY condition,repeat,test"):
      if not (0 <= row["test"] < protocol["tests_per_condition"] and
              0 <= row["repeat"] < protocol["trials_per_test"] and row["level"] == row["test"] % 4+1):
        raise ValueError("Trial indices/level allocation differ from protocol")
      key = (row["condition"], row["repeat"])
      if key not in plans:
        plans[key] = test_plan(entries[row["condition"]], protocol["tests_per_condition"],
                               row["repeat"], protocol["seed"])
      commands, _, _, types = plans[key]
      command = commands[row["test"]]
      if (tuple(command.astype(float)) != (row["cmd_vx"], row["cmd_vy"], row["cmd_yaw"])
          or command_sha(command) != row["command_sha"]):
        raise ValueError("Trial command differs from seeded test plan")
      bank = protocol["terrain_bank"][entries[row["condition"]].terrain_type]
      if row["terrain"] != bank[types[row["test"]]]["name"]:
        raise ValueError("Trial terrain assignment differs from test plan")
      if not 0 <= row["samples"] <= horizon:
        raise ValueError("Sample count exceeds horizon")
      if row["survival"] not in (0, 1) or bool(row["survival"]) != (row["failure"] == ""):
        raise ValueError("Failure and survival disagree")
      if not set(row["failure"].split(",")) <= {"", "tilt", "thigh_contact", "patch_exit", "numerical"}:
        raise ValueError("Unknown failure reason")
      if not math.isfinite(row["end_time_s"]) or not 0 <= row["end_time_s"] <= protocol["measurement_s"]:
        raise ValueError("Invalid trial end time")
      if row["survival"] and (row["samples"] != horizon or row["end_time_s"] != protocol["measurement_s"]):
        raise ValueError("Surviving trial lacks complete measurement")
      for metric in ("linear_error", "angular_error"):
        number = row[metric]
        if (number is None) != (row["samples"] == 0) or (number is not None and (not math.isfinite(number) or number < 0)):
          raise ValueError("Invalid tracking error")
    epte_results.verify(db, required="epte_contract" in manifest, planned_steps=horizon,
                        definition=manifest.get("epte_contract"))
    if table_rows(db, protocol) != json.loads((directory/"tracking_table.json").read_text()):
      raise ValueError("Tracking table differs from raw trials")
  return {"status": "verified", "conditions": len(names), "trials": planned,
          "protocol_sha256": manifest["protocol_sha256"]}


def compare_runs(reference, candidate, output):
  reference, candidate, output = Path(reference).resolve(), Path(candidate).resolve(), Path(output)
  checks = [verify_run(path) for path in (reference, candidate)]
  manifests = [json.loads((path/"manifest.json").read_text()) for path in (reference, candidate)]
  for key in ("protocol_sha256", "execution_sha256", "compiled_physics"):
    if manifests[0][key] != manifests[1][key]:
      raise ValueError(f"Cannot compare different {key}")
  with closing(open_results(f"file:{reference/'trials.sqlite'}?mode=ro")) as db:
    db.execute("ATTACH DATABASE ? AS candidate", (f"file:{candidate/'trials.sqlite'}?mode=ro",))
    mismatches = db.execute("""SELECT COUNT(*) FROM trials a JOIN candidate.trials b USING(condition,repeat,test)
      WHERE a.initial_sha != b.initial_sha OR a.command_sha != b.command_sha OR a.terrain != b.terrain""").fetchone()[0]
    if mismatches:
      raise ValueError("Test states, commands, or terrain assignments are not paired")
  tables = [json.loads((path/"tracking_table.json").read_text()) for path in (reference, candidate)]
  delta = []
  for a, b in zip(*tables):
    row = {key: a[key] for key in ("condition", "terrain_type", "velocity_type", "range_scale", "metric", "unit")}
    row.update(reference_error=a["error"], candidate_error=b["error"],
               delta_error=None if a["error"] is None or b["error"] is None else b["error"]-a["error"],
               delta_survival=b["survival"]-a["survival"], delta_coverage=b["coverage"]-a["coverage"],
               reference_measured_trials=a["measured_trials"], candidate_measured_trials=b["measured_trials"])
    delta.append(row)
  output.mkdir(parents=True, exist_ok=False)
  write_csv(output/"comparison.csv", delta)
  write_html_table(output, tables[0], [manifests[0]["label"], manifests[1]["label"], "候选 − 参考"],
                   "相同协议、相同指令及初始状态的配对比较。误差差值为负表示降低。", tables[1])
  lines = ["# HIM 风格跟踪误差对比", "", "同一协议和配对回合；差值 = 候选减参考，误差下降更好。", ""]
  lines += display_table(tables[0], [manifests[0]["label"], manifests[1]["label"], "Difference"], tables[1])
  lines += ["", "失败和缺失测量保留；对比存活/覆盖率后才能判断误差改善。见 `comparison.csv`。"]
  (output/"report.md").write_text("\n".join(lines)+"\n")
  write_json(output/"manifest.json", {"reference": str(reference), "candidate": str(candidate), "verified": checks})
  return delta
