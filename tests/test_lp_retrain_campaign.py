"""CPU-only admission supervisor guards; no process here uses CUDA."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts import run_lp_retrain_campaign as campaign
from scripts import run_lp_acrl_cycle as cycle


def test_preflight_budget_and_explicit_user_pause_do_not_restart(tmp_path,monkeypatch):
    obj=campaign.Campaign(SimpleNamespace(output_dir=tmp_path/'out'))
    obj.output.mkdir();obj.owns_output=True;obj.fingerprints={}
    monkeypatch.setattr(campaign,'validate_selected_runtime',lambda path:None)
    obj.started-=4*3600+1
    with pytest.raises(TimeoutError,match='admission'):obj.guard(True)
    obj.started+=4*3600+1
    (obj.output/'PAUSE').touch()
    with pytest.raises(RuntimeError,match='PAUSE'):obj.guard(True)
    obj.cleanup(RuntimeError('paused'))
    state=json.loads((obj.output/'state.json').read_text())
    assert state['status']=='paused_user'
    assert state['formal_runs_started']==0 and state['infrastructure_recoveries']==0


def test_changed_source_is_not_a_retriable_infrastructure_error(tmp_path,monkeypatch):
    obj=campaign.Campaign(SimpleNamespace(output_dir=tmp_path/'out'))
    monkeypatch.setattr(campaign,'ROOT',tmp_path)
    monkeypatch.setattr(campaign,'validate_selected_runtime',lambda path:None)
    source=tmp_path/'source.py';source.write_text('old')
    obj.fingerprints={'source.py':campaign.sha(source)}
    source.write_text('changed')
    with pytest.raises(RuntimeError,match='Frozen source'):obj.guard(True)


def test_planar_cycle_never_bypasses_the_initial_state_admission(tmp_path):
    args=SimpleNamespace(output_dir=tmp_path/'cycle',total=10001,max_wall_hours=36,
        recipe='planar_v3',terrain_representation='atlas',num_envs=12288)
    with pytest.raises(ValueError,match='admission'):
        cycle.Cycle(args).execute()
    assert not args.output_dir.exists()


def test_prior_failed_admission_time_is_still_charged(tmp_path,monkeypatch):
    obj=campaign.Campaign(SimpleNamespace(output_dir=tmp_path/'out'))
    obj.fingerprints={};obj.prior_preflight=3.9*3600;obj.started-=.2*3600
    monkeypatch.setattr(campaign,'validate_selected_runtime',lambda path:None)
    with pytest.raises(TimeoutError,match='admission'):obj.guard(True)


def test_duplicate_campaign_never_overwrites_existing_state(tmp_path):
    obj=campaign.Campaign(SimpleNamespace(output_dir=tmp_path/'out'))
    obj.output.mkdir();state=obj.output/'state.json';state.write_text('{"status":"running","owner":"other"}')
    with pytest.raises(FileExistsError):obj.execute()
    obj.cleanup(RuntimeError('duplicate'))
    assert json.loads(state.read_text())=={'status':'running','owner':'other'}


def test_short_train_debit_survives_failed_previous_admission(tmp_path):
    obj=campaign.Campaign(SimpleNamespace(output_dir=tmp_path/'out'))
    obj.output.mkdir()
    obj.ledger['preflight_update_target_debit']=101
    obj.ledger['attempts']=[{'status':'failed','short_training_update_target_debit':101},{'status':'running'}]
    obj.reserve_short_training(101)
    assert obj.ledger['preflight_update_target_debit']==202
    assert obj.ledger['attempts'][-1]['short_training_update_target_debit']==101
    assert json.loads((obj.output/'state.json').read_text())['preflight_update_target_debit']==202
    with pytest.raises(RuntimeError,match='already reserved'):
        obj.reserve_short_training(101)
    assert obj.ledger['preflight_update_target_debit']==202


def test_no_preflight_after_formal_run_allocation(tmp_path):
    obj=campaign.Campaign(SimpleNamespace(output_dir=tmp_path/'out'))
    obj.ledger['formal_runs_started']=1
    obj.ledger['attempts']=[{}]
    with pytest.raises(RuntimeError,match='single formal'):
        obj.reserve_short_training(101)
    assert 'short_training_update_target_debit' not in obj.ledger['attempts'][-1]
