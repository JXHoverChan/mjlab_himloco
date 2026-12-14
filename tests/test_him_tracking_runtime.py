"""Keep dependency provenance compatible with the evaluator's empty-output contract."""
import json
import sys
from types import SimpleNamespace

from scripts import benchmark_him_tracking


def test_worker_checks_runtime_before_evaluation_and_archives_it_after(tmp_path, monkeypatch):
  checkpoint = tmp_path / 'model.pt'
  checkpoint.write_bytes(b'checkpoint fixture')
  output = tmp_path / 'benchmark'
  calls = []
  runtime = {'collision_convex_sha256': 'validated', 'pid': 123}

  def verify():
    calls.append('verify')
    return runtime

  def evaluate(source, directory, **kwargs):
    assert calls == ['verify']
    assert source == checkpoint
    # run_benchmark refuses any existing artifact except the parent command/log.
    assert not directory.exists()
    directory.mkdir()
    calls.append('evaluate')
    (directory / 'manifest.json').write_text('{}')

  monkeypatch.setattr(benchmark_him_tracking, 'verify_runtime', verify)
  monkeypatch.setitem(sys.modules, 'src.benchmarks.him_tracking.runner',
                      SimpleNamespace(run_benchmark=evaluate))
  monkeypatch.setattr(sys, 'argv', ['benchmark_him_tracking', 'run', '--worker',
      '--checkpoint', str(checkpoint), '--output-dir', str(output),
      '--tests', '512', '--repeats', '1', '--batch-size', '512'])
  benchmark_him_tracking.main()
  assert calls == ['verify', 'evaluate']
  assert json.loads((output / 'runtime.json').read_text()) == {
    **runtime, 'role': 'him_tracking_benchmark'}
