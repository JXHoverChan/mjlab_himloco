"""Shared cross-engine scoring and additive SQLite/merge/report contracts."""
import ast
import json
from pathlib import Path
import sqlite3

import pytest
import torch

from src.benchmarks.him_tracking import epte_results
from src.benchmarks.him_tracking.results import SCHEMA, store
from src.tasks.velocity.mdp.epte import EpteAccumulator


def make_rows():
  rows = []
  for i, (samples, failure) in enumerate(((4, ''), (2, 'tilt'), (0, 'tilt'))):
    rows.append(dict(condition='test', repeat=0, test=i, level=1, terrain='flat',
                     initial_sha='x', command_sha='y', cmd_vx=1., cmd_vy=0., cmd_yaw=0.,
                     linear_error=.25 if samples else None, angular_error=0. if samples else None,
                     samples=samples, survival=int(not failure), failure=failure,
                     end_time_s=samples * .02))
  return rows


def synthetic_trajectory():
  acc = EpteAccumulator(3, 4)
  acc.clear(slice(None))
  commands = torch.tensor([[1., 0., 0.]]).repeat(3, 1)
  for step in range(4):
    # Third episode already failed during warmup: never a valid measurement.
    active = torch.tensor([True, step < 2, False])
    failed = torch.tensor([False, step == 1, False])
    acc.update(torch.tensor([[.75, 0.]]).repeat(3, 1), torch.zeros(3), commands, failed, mask=active)
  return acc


def database():
  db = sqlite3.connect(':memory:')
  db.row_factory = sqlite3.Row
  db.executescript(SCHEMA)
  return db


def test_both_engines_share_formula_and_preserve_legacy_fields(tmp_path):
  a, b = database(), database()
  first = make_rows()
  original = [r.copy() for r in first]
  second = make_rows()
  epte_results.attach_rows(first, synthetic_trajectory())
  epte_results.attach_rows(second, synthetic_trajectory())
  assert first == second
  assert all({k: r[k] for k in o} == o for r, o in zip(first, original))
  for db, rows in ((a, first), (b, second)):
    store(db, rows)
    assert epte_results.verify(db, required=True)['status'] == 'verified'
  assert all('epte_joint' not in row for row in first)  # historical trials schema stays positional
  assert first[0]['_epte']['epte_joint'] == .125
  assert first[1]['_epte']['epte_joint'] == .78125
  assert first[2]['_epte']['epte_joint'] == 1.
  text = epte_results.write_report(tmp_path, a)
  assert '100%' in text and (tmp_path/'epte_table.csv').exists()
  c = database()
  c.executemany('INSERT INTO trials VALUES (' + ','.join('?' for _ in range(16)) + ')',
                a.execute('SELECT * FROM trials'))
  epte_results.copy_extension(c, a)
  assert epte_results.summary_rows(c) == epte_results.summary_rows(b)
  c.execute('UPDATE epte_trials SET epte_joint=.1 WHERE test=1')
  with pytest.raises(ValueError):
    epte_results.verify(c)


def test_old_results_are_not_fabricated(tmp_path):
  db = database()
  store(db, make_rows())
  assert epte_results.verify(db)['status'] == 'not_collected'
  assert '未采集' in epte_results.write_report(tmp_path, db)
  assert not (tmp_path/'epte_table.csv').exists()
  with pytest.raises(ValueError):
    epte_results.verify(db, required=True)


def test_actual_engine_sources_invoke_same_accumulator_and_writer():
  for file in ('src/benchmarks/him_tracking/runner.py', 'sim2sim/benchmark_isaaclab.py'):
    tree = ast.parse(Path(file).read_text())
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert 'src.tasks.velocity.mdp.epte' in imported
    text = Path(file).read_text()
    assert 'epte_results.attach_rows' in text
    assert '.update(' in text


def test_reporting_does_not_require_a_simulator_or_torch():
  import subprocess
  import sys
  subprocess.run([sys.executable, '-c',
    "import sys; sys.modules['torch']=None; sys.modules['mjlab']=None; "
    "from src.benchmarks.him_tracking import epte_results; "
    "assert epte_results.EpteConfig().sha256()"], check=True)


def test_metric_contract_and_planned_horizon_must_match_manifest():
  from src.tasks.velocity.mdp.epte import EpteConfig
  db = database()
  store(db, epte_results.attach_rows(make_rows(), synthetic_trajectory()))
  with pytest.raises(ValueError, match='planned length'):
    epte_results.verify(db, planned_steps=500)
  definition = EpteConfig().contract()
  definition['zero_linear_scale'] = 1.
  with pytest.raises(ValueError, match='Manifest'):
    epte_results.verify(db, definition=definition)
