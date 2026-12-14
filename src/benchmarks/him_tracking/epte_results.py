"""Additive EPTE-SP result tables shared by mjlab and Isaac Lab.

The historical positional trials schema and its raw-error definitions stay
unchanged. Old databases without this extension are explicitly 'not collected'.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from src.tasks.velocity.mdp.epte import EpteConfig

FIELDS = ("condition", "repeat", "test", "planned_steps", "valid_steps", "elapsed_steps",
          "error_xy_sum", "error_yaw_sum", "raw_xy_sum", "raw_yaw_sum",
          "relative_xy_sum", "relative_yaw_sum", "epte_xy", "epte_yaw", "epte_joint")
SCHEMA = """
CREATE TABLE IF NOT EXISTS epte_contract (id INTEGER PRIMARY KEY CHECK(id=1), definition TEXT NOT NULL, sha256 TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS epte_trials (
 condition TEXT NOT NULL, repeat INTEGER NOT NULL, test INTEGER NOT NULL,
 planned_steps INTEGER NOT NULL, valid_steps INTEGER NOT NULL, elapsed_steps INTEGER NOT NULL,
 error_xy_sum REAL NOT NULL, error_yaw_sum REAL NOT NULL,
 raw_xy_sum REAL NOT NULL, raw_yaw_sum REAL NOT NULL,
 relative_xy_sum REAL NOT NULL, relative_yaw_sum REAL NOT NULL,
 epte_xy REAL NOT NULL, epte_yaw REAL NOT NULL, epte_joint REAL NOT NULL,
 PRIMARY KEY(condition, repeat, test)
);
"""


def available(db):
  return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='epte_contract'").fetchone() is not None


def initialize(db, cfg=EpteConfig()):
  db.executescript(SCHEMA)
  existing = db.execute("SELECT sha256 FROM epte_contract WHERE id=1").fetchone()
  if existing and existing[0] != cfg.sha256():
    raise ValueError("EPTE result definition mismatch")
  with db:
    db.execute("INSERT OR IGNORE INTO epte_contract VALUES (1,?,?)",
               (json.dumps(cfg.contract(), sort_keys=True), cfg.sha256()))


def attach_rows(rows, accumulator):
  """Attach measurements, including n=0 warmup failures, to existing trial rows."""
  n = len(rows)
  if accumulator.invalid[:n].any():
    raise FloatingPointError("Numerically invalid EPTE benchmark; preserve diagnostics, do not publish a score")
  values = {name: buf[:n].cpu().tolist() for name, buf in
            (("valid", accumulator.valid_steps), ("elapsed", accumulator.elapsed),
             ("sum", accumulator.error_sum), ("raw", accumulator.raw_sum),
             ("relative", accumulator.relative_sum), ("errors", accumulator.errors()))}
  for i, row in enumerate(rows):
    e_xy, e_yaw = values["errors"][i]
    row["_epte"] = {**{k: row[k] for k in FIELDS[:3]}, "planned_steps": accumulator.planned_steps,
                    "valid_steps": values["valid"][i], "elapsed_steps": values["elapsed"][i],
                    "error_xy_sum": values["sum"][i][0], "error_yaw_sum": values["sum"][i][1],
                    "raw_xy_sum": values["raw"][i][0], "raw_yaw_sum": values["raw"][i][1],
                    "relative_xy_sum": values["relative"][i][0],
                    "relative_yaw_sum": values["relative"][i][1],
                    "epte_xy": e_xy, "epte_yaw": e_yaw, "epte_joint": (e_xy + e_yaw)/2}
  return rows


def store(db, rows):
  extension = [r["_epte"] for r in rows if "_epte" in r]
  if extension and len(extension) != len(rows):
    raise ValueError("Mixed collected/uncollected EPTE batch")
  if extension:
    initialize(db)
    with db:
      db.executemany(f"INSERT INTO epte_trials VALUES ({','.join('?' for _ in FIELDS)})",
                     [tuple(r[k] for k in FIELDS) for r in extension])


def verify(db, *, required=False, planned_steps=None, definition=None):
  if not available(db):
    if required:
      raise ValueError("EPTE contract/measurements missing")
    return {"status": "not_collected"}
  contract = db.execute("SELECT definition,sha256 FROM epte_contract WHERE id=1").fetchone()
  expected = EpteConfig()
  if definition is not None and definition != expected.contract():
    raise ValueError("Manifest EPTE definition differs from the shared score contract")
  if not contract or json.loads(contract[0]) != expected.contract() or contract[1] != expected.sha256():
    raise ValueError("Unknown EPTE result contract")
  if db.execute("SELECT COUNT(*) FROM trials").fetchone()[0] != db.execute("SELECT COUNT(*) FROM epte_trials").fetchone()[0]:
    raise ValueError("EPTE trial catalogue incomplete")
  query = ("SELECT e.*,t.survival,t.samples FROM epte_trials e LEFT JOIN trials t "
           "USING(condition,repeat,test)")
  for entry in db.execute(query):
    r = dict(entry)
    if r['survival'] is None:
      raise ValueError("Orphan EPTE trial")
    k, n, elapsed = r["planned_steps"], r["valid_steps"], r["elapsed_steps"]
    if planned_steps is not None and k != planned_steps:
      raise ValueError("EPTE planned length differs from the benchmark protocol")
    if not 0 <= n <= elapsed <= k or k <= 0:
      raise ValueError("Invalid EPTE physical step counts")
    if r['survival']:
      if not n == elapsed == k == r['samples']:
        raise ValueError("Surviving EPTE episode must complete all physical steps")
    elif n != max(0, r['samples'] - 1):
      raise ValueError("EPTE failure frame counted as valid or tail/reset samples mixed")
    for name in FIELDS[6:]:
      if not math.isfinite(r[name]) or r[name] < 0:
        raise ValueError("Invalid EPTE numeric value")
    expected_values = [(r[f"error_{axis}_sum"] + k - n)/k for axis in ('xy', 'yaw')]
    if any(r[f"error_{axis}_sum"] > n + 1e-8 for axis in ('xy', 'yaw')):
      raise ValueError("EPTE capped error sum exceeds valid steps")
    if any(not 0 <= r[key] <= 1 for key in ('epte_xy', 'epte_yaw', 'epte_joint')):
      raise ValueError("EPTE outside [0,1]")
    if any(not math.isclose(r[f'epte_{axis}'], value, abs_tol=1e-12)
           for axis, value in zip(('xy', 'yaw'), expected_values)) or not math.isclose(
             r['epte_joint'], sum(expected_values)/2, abs_tol=1e-12):
      raise ValueError("EPTE formula does not match saved step sums")
  return {"status": "verified", "sha256": expected.sha256()}


def summary_rows(db):
  if not available(db):
    return []
  return [dict(row) for row in db.execute("""
    SELECT t.condition,t.level,COUNT(*) trials,AVG(e.epte_xy) epte_xy,
      AVG(e.epte_yaw) epte_yaw,AVG(e.epte_joint) epte_joint,
      AVG(t.survival) survival_rate,AVG(1.0*e.valid_steps/e.planned_steps) valid_coverage
    FROM epte_trials e JOIN trials t USING(condition,repeat,test)
    GROUP BY t.condition,t.level ORDER BY t.condition,t.level
  """)]


def write_report(output, db):
  output = Path(output)
  rows = summary_rows(db)
  if not rows:
    return "\n## EPTE-SP\n\n未采集；不从历史聚合误差估算。\n"
  verify(db, required=True)
  (output/'epte_table.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
  with (output/'epte_table.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  return ("\n## EPTE-SP（越小越好）\n\n"
          "逐工况、逐等级结果见 `epte_table.csv` / `epte_table.json`；值 1 表示 100%。"
          "失败帧及未完成时段计最大误差，warmup 失败记 100%；不替代上面的原始误差和存活率。\n")


def copy_extension(destination, source):
  """Merge only matching collected contracts; never fabricate old measurements."""
  if not available(source):
    raise ValueError("Cannot merge missing EPTE extension into a collected run")
  verify(source, required=True)
  initialize(destination)
  rows = source.execute(f"SELECT {','.join(FIELDS)} FROM epte_trials").fetchall()
  with destination:
    destination.executemany(f"INSERT INTO epte_trials VALUES ({','.join('?' for _ in FIELDS)})", rows)
