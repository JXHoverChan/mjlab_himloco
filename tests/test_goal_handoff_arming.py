"""An authorized pause must not race against an unrelated two-minute timer."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import pytest

from scripts import watch_lp_acrl_goal as watcher


def setup(monkeypatch, *, pause_at):
    clock=[0.]
    monkeypatch.setattr(watcher.time,'time',lambda:clock[0])
    monkeypatch.setattr(watcher.time,'sleep',lambda n:clock.__setitem__(0,clock[0]+n))
    initial=dict(objective='fixed goal',status='active',createdAt=1,updatedAt=2,
        tokenBudget=None,tokensUsed=0)
    config=dict(armed_at=datetime.fromtimestamp(0,timezone.utc).isoformat(),
        max_watch_hours=.1,objective_sha256=hashlib.sha256(b'fixed goal').hexdigest(),
        current_campaign_pointer=None,remote_state='/authorized/state.json')
    class Rpc:
        def call(self,method,params):
            assert method=='thread/goal/get'
            return {'goal':{**initial,**({'status':'paused','updatedAt':3} if clock[0]>=pause_at else {})}}
    return Rpc(),config,initial,clock


def test_pause_after_old_arming_timeout_is_observed(monkeypatch):
    rpc,config,initial,clock=setup(monkeypatch,pause_at=150)
    pause,status=watcher.await_authorized_pause(rpc,config,initial)
    assert status=='armed' and pause=={'createdAt':1,'updatedAt':3,'tokenBudget':None}
    assert clock[0]==150


def test_waiting_for_pause_cannot_extend_the_existing_watch_deadline(monkeypatch):
    rpc,config,initial,clock=setup(monkeypatch,pause_at=1000)
    pause,status=watcher.await_authorized_pause(rpc,config,initial)
    assert pause is None and status=='disarmed_watch_budget' and clock[0]==360


def test_manual_hold_disarms_while_waiting_without_pausing_goal(monkeypatch,tmp_path):
    rpc,config,initial,clock=setup(monkeypatch,pause_at=150)
    hold=tmp_path/'MANUAL_GOAL_HOLD';hold.touch()
    config['manual_goal_hold']=str(hold)
    pause,status=watcher.await_authorized_pause(rpc,config,initial)
    assert pause is None and status=='disarmed_user_hold' and clock[0]==0
