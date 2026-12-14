"""The wait process is not an LLM, and may only wake this user-paused goal."""
import hashlib

import pytest

from scripts.watch_lp_acrl_goal import pending_events,may_resume


def test_training_completion_and_assessment_are_separate_persistent_events():
  assert pending_events({'status':'running','completed_updates':0,'stages':[]})==[]
  assert pending_events({'status':'running','completed_updates':2001,'stages':[]})==['training_complete:2001']
  events=pending_events({'status':'failed','completed_updates':5401,
                        'stages':[{'completed_updates':2001}]})
  assert events==['training_complete:5401','evaluation_complete:2001','cycle_failed']


@pytest.mark.parametrize('status',['active','complete','blocked','usageLimited','budgetLimited'])
def test_watcher_does_not_override_active_work_completion_or_resource_limits(status):
  goal={'objective':'approved task','status':status}
  expected=hashlib.sha256(b'approved task').hexdigest()
  assert may_resume(goal,expected)[0] is False


def test_only_user_paused_matching_goal_can_resume():
  expected=hashlib.sha256(b'approved task').hexdigest()
  assert may_resume({'objective':'approved task','status':'paused'},expected)[0]
  assert not may_resume({'objective':'different task','status':'paused'},expected)[0]
  assert not may_resume(None,expected)[0]


def test_watcher_requires_explicit_compatible_codex_binary(monkeypatch, tmp_path):
  """Do not silently select a different global CLI from the active IDE."""
  import sys
  import scripts.watch_lp_acrl_goal as watcher
  def no_external_calls(*args, **kwargs):
    raise AssertionError('Argument parsing must reject the omitted binary before any RPC')
  monkeypatch.setattr(watcher, 'GoalRpc', no_external_calls)
  monkeypatch.setattr(sys, 'argv', ['watch_lp_acrl_goal', '--remote-state',
    '/XYFS02/HDD_POOL/sysu_pww/sysu_pww_2/jxchen/himloco/artifacts/experiment/lp_acrl_target10001/test/state.json',
    '--output-dir', str(tmp_path/'watcher')])
  with pytest.raises(SystemExit) as error:
    watcher.main()
  assert error.value.code == 2
  assert not (tmp_path/'watcher').exists()



def test_watcher_preflight_checks_exact_thread_and_checkout():
  from scripts.watch_lp_acrl_goal import validate_thread_metadata, THREAD, ROOT
  metadata = {'id': THREAD, 'cwd': str(ROOT), 'status': {'type': 'notLoaded'}}
  assert validate_thread_metadata(metadata) == {'id': THREAD, 'cwd': str(ROOT)}
  with pytest.raises(RuntimeError, match='different thread'):
    validate_thread_metadata({**metadata, 'id': 'another-thread'})
  with pytest.raises(RuntimeError, match='working directory'):
    validate_thread_metadata({**metadata, 'cwd': '/tmp/different-checkout'})


def test_native_goal_wakeup_does_not_request_an_exclusive_thread_writer():
  from scripts.watch_lp_acrl_goal import activate_for_event, THREAD, ROOT
  calls = []
  class Rpc:
    def call(self, method, params):
      calls.append(method)
      if method == 'thread/read':
        return {'thread': {'id': THREAD, 'cwd': str(ROOT)}}
      if method == 'thread/goal/set':
        return {'goal': {'status': 'active'}}
      raise AssertionError('Native goal wake-up must not resume a second writer')
  allowed, reason = activate_for_event(Rpc(), {'objective':'approved task','status':'paused'},
    hashlib.sha256(b'approved task').hexdigest())
  assert allowed is True and reason == 'user_authorized_event_resume'
  assert calls == ['thread/read', 'thread/goal/set']


def test_native_goal_wakeup_checks_checkout_before_changing_goal():
  from scripts.watch_lp_acrl_goal import activate_for_event, THREAD
  calls = []
  class Rpc:
    def call(self, method, params):
      calls.append(method)
      assert method == 'thread/read'
      return {'thread': {'id': THREAD, 'cwd': '/tmp/wrong-checkout'}}
  with pytest.raises(RuntimeError, match='working directory'):
    activate_for_event(Rpc(), {'objective':'approved task','status':'paused'},
      hashlib.sha256(b'approved task').hexdigest())
  assert calls == ['thread/read']


def test_resume_protocol_errors_are_not_silently_treated_as_writer_waits():
  from scripts.watch_lp_acrl_goal import activate_for_event, RpcError
  class Rpc:
    def call(self, method, params):
      raise RpcError(method, {'code': -32601, 'message': 'paginated_threads is not supported yet'})
  with pytest.raises(RpcError):
    activate_for_event(Rpc(), {'objective':'approved task','status':'paused'},
      hashlib.sha256(b'approved task').hexdigest())


def test_ssh_timeout_terminates_proxy_descendants_not_only_the_ssh_parent(tmp_path):
  """ProxyCommand lives in the same process group and must not become orphaned."""
  import json, os, subprocess, sys, time
  from scripts.watch_lp_acrl_goal import run_monitored_command
  pid_file=tmp_path/'proxy_pid.json'
  code=('import json,subprocess,sys,time; '
        'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(3600)"]); '
        f'open({str(pid_file)!r},"w").write(json.dumps(p.pid)); '
        'time.sleep(3600)')
  with pytest.raises(subprocess.TimeoutExpired):
    run_monitored_command([sys.executable,'-c',code],timeout=1)
  assert pid_file.exists(), 'Fixture must actually create the proxy child before timing out'
  pid=json.loads(pid_file.read_text())
  status_path=__import__('pathlib').Path(f'/proc/{pid}/stat')
  if status_path.exists():
    assert status_path.read_text().split()[2]=='Z', 'A live proxy survived its timed-out parent'


def test_successful_monitored_command_preserves_stdout_and_exit_code():
  import sys
  from scripts.watch_lp_acrl_goal import run_monitored_command
  result=run_monitored_command([sys.executable,'-c','print("state read");raise SystemExit(3)'],timeout=5)
  assert result.returncode==3 and result.stdout=='state read\n'


def test_handled_events_must_be_actual_events_in_the_current_remote_snapshot():
  from scripts.watch_lp_acrl_goal import validate_handled_events
  remote={'status':'running','completed_updates':6601,'stages':[{'completed_updates':6601}]}
  assert validate_handled_events(remote,['training_complete:6601','evaluation_complete:6601']) == [
    'training_complete:6601','evaluation_complete:6601']
  with pytest.raises(ValueError,match='not present'):
    validate_handled_events(remote,['cycle_complete_budget_exhausted'])


def test_event_wakeup_preserves_automatic_origin():
  from scripts.watch_lp_acrl_goal import activate_for_event, THREAD, ROOT
  calls = []
  class Rpc:
    def call(self, method, params):
      calls.append((method, params))
      if method == 'thread/read':
        return {'thread': {'id': THREAD, 'cwd': str(ROOT)}}
      if method == 'thread/goal/set':
        return {'goal': {'status': 'active'}}
      raise AssertionError(method)
  activate_for_event(Rpc(), {'objective':'approved task','status':'paused'},
    hashlib.sha256(b'approved task').hexdigest())
  assert calls[-1][1]['origin'] == 'automatic'


def test_queue_notification_is_explicit_automation_and_never_starts_a_second_turn(tmp_path):
  from scripts.watch_lp_acrl_goal import queue_event_notification, THREAD
  queue = []; calls = []
  config = {'remote_state':'/authorized/state.json', 'objective_sha256':'approved-hash'}
  remote = {'status':'running','started':'fixed-run','completed_updates':2001}
  class Rpc:
    def call(self, method, params):
      calls.append(method)
      assert params['threadId'] == THREAD
      if method == 'thread/queue/list':
        return {'data':list(queue), 'nextCursor':None}
      if method == 'thread/queue/add':
        item = {'id':'only-new-message', 'clientUserMessageId':params['clientUserMessageId'],
                'input':params['input']}
        queue.append(item)
        return {'queuedSubmission':item}
      raise AssertionError('No thread/resume, queue/start or independent model is permitted')
  rpc = Rpc()
  first = queue_event_notification(rpc, config, ['training_complete:2001'],remote,tmp_path)
  again = queue_event_notification(rpc, config, ['training_complete:2001'],remote,tmp_path)
  assert first == again
  assert calls.count('thread/queue/add') == 1
  text = queue[0]['input'][0]['text']
  assert '自动事件通知' in text and '不是新的用户指令' in text
  assert '/authorized/state.json' in text and '不要重复启动' in text
  assert str(tmp_path/'continuation_observed.json') in text


def test_queue_notification_respects_unrelated_user_messages_and_pagination(tmp_path):
  from scripts.watch_lp_acrl_goal import queue_event_notification
  calls = []; added = []
  class Rpc:
    def call(self, method, params):
      calls.append((method, params))
      if method == 'thread/queue/list':
        if not params.get('cursor'):
          return {'data':[{'id':'user-message','clientUserMessageId':'user-id','input':[]}],
                  'nextCursor':'next-page'}
        return {'data':added, 'nextCursor':None}
      if method == 'thread/queue/add':
        value = {'id':'our-message','clientUserMessageId':params['clientUserMessageId'],
                 'input':params['input']}
        added.append(value)
        return {'queuedSubmission':value}
      raise AssertionError('User queue messages must not be deleted or started')
  queue_event_notification(Rpc(), {'remote_state':'/state.json','objective_sha256':'hash'},
    ['cycle_failed'], {'status':'failed','started':'run'}, tmp_path)
  assert any(params.get('cursor') == 'next-page' for method,params in calls)
  assert len(added) == 1


def test_unsupported_native_delivery_api_stops_instead_of_polling_forever(monkeypatch,tmp_path):
  import sys
  import scripts.watch_lp_acrl_goal as watcher
  class Rpc:
    def __init__(self,*args):pass
    def close(self):pass
    def call(self,method,params):
      if method=='thread/goal/get':return {'goal':{'objective':'approved','status':'paused'}}
      if method=='thread/read':return {'thread':{'id':watcher.THREAD,'cwd':str(watcher.ROOT)}}
      raise watcher.RpcError(method,{'code':-32601,'message':'native API unavailable'})
  monkeypatch.setattr(watcher,'GoalRpc',Rpc)
  monkeypatch.setattr(watcher.subprocess,'check_output',lambda *a,**k:'test CLI')
  monkeypatch.setattr(watcher,'read_remote_state',lambda p:{'status':'running','started':'run','completed_updates':2})
  def not_a_transient_error(*args):raise AssertionError('Protocol rejection is not a transient SSH error')
  monkeypatch.setattr(watcher.time,'sleep',not_a_transient_error)
  monkeypatch.setattr(sys,'argv',['watcher','--remote-state',watcher.REMOTE_ROOT+
    '/artifacts/experiment/lp_acrl_target10001/test/state.json','--output-dir',str(tmp_path),
    '--codex','/explicit/native/codex'])
  with pytest.raises(watcher.RpcError):watcher.main()
  import json
  assert json.loads((tmp_path/'watcher_state.json').read_text())['status']=='native_delivery_failed'


def test_handled_at_arm_audit_is_not_mutated_by_later_deliveries(monkeypatch, tmp_path):
  """A later notification must not be retroactively recorded as handled at arm."""
  import json
  import sys
  import scripts.watch_lp_acrl_goal as watcher
  original_handled = ['training_complete:2001', 'evaluation_complete:2001']
  snapshots = iter([
    {'status':'running', 'started':'same-run', 'completed_updates':2001,
     'stages':[{'completed_updates':2001}]},
    {'status':'running', 'started':'same-run', 'completed_updates':5401,
     'stages':[{'completed_updates':2001}]},
  ])
  class Rpc:
    def __init__(self, *args): pass
    def close(self): pass
    def call(self, method, params):
      if method == 'thread/goal/get':
        return {'goal': {'objective':'approved', 'status':'paused'}}
      if method == 'thread/read':
        return {'thread': {'id':watcher.THREAD, 'cwd':str(watcher.ROOT)}}
      if method == 'thread/goal/set':
        return {'goal': {'status':'active'}}
      raise AssertionError(method)
  def queue_notification(rpc, config, events, remote, event_dir):
    assert events == ['training_complete:5401']
    event_dir.mkdir(parents=True)
    return {'delivery':'test acknowledged, no real RPC or model turn'}
  monkeypatch.setattr(watcher, 'GoalRpc', Rpc)
  monkeypatch.setattr(watcher.subprocess, 'check_output', lambda *a, **k: 'test CLI')
  monkeypatch.setattr(watcher, 'read_remote_state', lambda path: next(snapshots))
  monkeypatch.setattr(watcher, 'queue_event_notification', queue_notification)
  monkeypatch.setattr(sys, 'argv', ['watcher', '--remote-state', watcher.REMOTE_ROOT +
    '/artifacts/experiment/lp_acrl_target10001/test/state.json', '--output-dir', str(tmp_path),
    '--codex', '/explicit/native/codex', '--one-shot',
    '--handled-event', original_handled[0], '--handled-event', original_handled[1]])
  watcher.main()
  state = json.loads((tmp_path/'watcher_state.json').read_text())
  assert state['seen'] == original_handled + ['training_complete:5401']
  assert state['explicitly_handled_at_arm']['events'] == original_handled


def test_assessment_policy_avoids_training_only_wakeups():
  from scripts.watch_lp_acrl_goal import selected_events
  state={'status':'running','completed_updates':5401,'preflight_complete':True,
         'startup_verified':True,'stages':[{'completed_updates':2001}]}
  assert selected_events(state,'assessment-or-error')==['evaluation_complete:2001']
  state['stages'].append({'completed_updates':5401})
  assert selected_events(state,'assessment-or-error')==['evaluation_complete:2001','evaluation_complete:5401']
  assert selected_events(state,'all')==pending_events(state)
  with pytest.raises(ValueError,match='Unknown notification policy'):
    selected_events(state,'unknown')


def test_exact_driver_loss_wakes_without_waiting_for_state_file_update():
  from scripts.watch_lp_acrl_goal import selected_events
  state={'status':'running','completed_updates':0,'_watcher_process':{'driver_pid':12,'driver_exists':False}}
  assert selected_events(state,'assessment-or-error')==['cycle_driver_missing']
  state['_watcher_process']['driver_exists']=True
  assert selected_events(state,'assessment-or-error')==[]
  state['_watcher_process']['driver_exists']=None
  assert selected_events(state,'assessment-or-error')==[]
  state.update(status='failed',_watcher_process={'driver_exists':False})
  assert selected_events(state,'assessment-or-error')==['cycle_failed']


def test_remote_state_probe_observes_driver_without_writing_state(monkeypatch):
  import scripts.watch_lp_acrl_goal as watcher
  import subprocess
  calls=[]
  def run(command,timeout):
    calls.append(command)
    return subprocess.CompletedProcess(command,0,'{"status":"running","_watcher_process":{"driver_exists":true}}','')
  monkeypatch.setattr(watcher,'run_monitored_command',run)
  result=watcher.read_remote_state(watcher.REMOTE_ROOT+'/artifacts/experiment/blind_locomotion_v2/test/state.json')
  assert result['_watcher_process']['driver_exists'] is True
  assert '/proc' in calls[0][-1] and '/opt/venv/bin/python -c' in calls[0][-1]
  assert 'write_text' not in calls[0][-1] and 'kill' not in calls[0][-1]


def test_manual_hold_never_wakes_or_drains_pending_evaluation():
  from scripts.watch_lp_acrl_goal import selected_events
  state={'status':'running','stages':[{'completed_updates':501}],
         '_watcher_process':{'user_hold':True}}
  assert selected_events(state,'assessment-or-error')==[]
  assert selected_events({**state,'status':'paused_user','_watcher_process':{}},'all')==[]
  assert selected_events({**state,'_watcher_process':{'user_hold':False}},'assessment-or-error')==['evaluation_complete:501']


def test_active_pointer_rejects_a_stale_watcher(tmp_path):
  import json
  from scripts.watch_lp_acrl_goal import current_campaign_matches
  p=tmp_path/'current_campaign.json'
  p.write_text(json.dumps({'remote_state':'/campaign/current/state.json'}))
  assert current_campaign_matches(p,'/campaign/current/state.json')
  assert not current_campaign_matches(p,'/campaign/old/state.json')


@pytest.mark.parametrize('change,expected', [
  ({}, (True,'user_authorized_event_resume')),
  ({'updatedAt':13}, (False,'goal_pause_changed')),
  ({'createdAt':1}, (False,'goal_pause_changed')),
  ({'status':'active'}, (False,'goal_active')),
  ({'status':'blocked'}, (False,'goal_blocked')),
  ({'status':'usageLimited'}, (False,'goal_usageLimited')),
  ({'status':'budgetLimited'}, (False,'goal_budgetLimited')),
  ({'tokensUsed':100}, (False,'goal_budgetLimited')),
  ({'objective':'another objective'}, (False,'objective_changed')),
])
def test_event_wait_only_resumes_its_authorized_pause(change,expected):
  from scripts.watch_lp_acrl_goal import pause_revision
  paused={'objective':'approved task','status':'paused','createdAt':5,'updatedAt':12,
          'tokenBudget':100,'tokensUsed':50}
  expected_hash=hashlib.sha256(paused['objective'].encode()).hexdigest()
  assert may_resume(paused|change,expected_hash,authorized_pause=pause_revision(paused))==expected


def test_event_wait_rechecks_pause_and_hold_after_queue():
  from scripts.watch_lp_acrl_goal import ROOT,THREAD,activate_for_event,pause_revision
  paused={'objective':'approved','status':'paused','createdAt':1,'updatedAt':2,
          'tokenBudget':None,'tokensUsed':7}
  objective_hash=hashlib.sha256(paused['objective'].encode()).hexdigest()
  class Rpc:
    def __init__(self, goal): self.goal=goal
    def call(self, method, params):
      if method=='thread/read':return {'thread':{'id':THREAD,'cwd':str(ROOT)}}
      if method=='thread/goal/get':return {'goal':self.goal}
      raise AssertionError('A superseded pause or manual hold must not be activated')
  assert activate_for_event(Rpc(paused|{'updatedAt':3}),paused,objective_hash,
      authorized_pause=pause_revision(paused))==(False,'goal_pause_changed')
  assert activate_for_event(Rpc(paused),paused,objective_hash,
      authorized_pause=pause_revision(paused),stop_reason=lambda:'disarmed_user_hold')==(False,'disarmed_user_hold')


def test_event_wait_binds_pause_and_only_delivers_new_complete_assessment(monkeypatch,tmp_path):
  import json
  import sys
  import scripts.watch_lp_acrl_goal as watcher
  remote_state=watcher.REMOTE_ROOT+'/artifacts/experiment/blind_locomotion_v2/test/state.json'
  active={'objective':'approved','status':'active','createdAt':1,'updatedAt':2,
          'tokenBudget':None,'tokensUsed':7}
  paused=active|{'status':'paused','updatedAt':3}
  objective_hash=hashlib.sha256(active['objective'].encode()).hexdigest()
  policy=tmp_path/'lifecycle.json'
  policy.write_text(json.dumps({'schema':'blind-locomotion-goal-event-wait-v1',
     'thread_id':watcher.THREAD,'frozen_contract_sha256':'frozen'}))
  pointer=tmp_path/'current_campaign.json'
  pointer.write_text(json.dumps({'remote_state':remote_state,'objective_sha256':objective_hash,
     'goal_contract_sha256':'frozen','goal_lifecycle_policy':str(policy)}))
  goals=iter([active,paused,paused,paused])
  snapshot={'status':'running','started':'same-run','stages':[{'completed_updates':2001}],
      'completed_updates':2001,'_watcher_plan_contract_sha256':'frozen','_watcher_process':{'driver_exists':True}}
  snapshots=iter([snapshot,snapshot|{'completed_updates':5401},
      snapshot|{'completed_updates':5401,'stages':snapshot['stages']+[{'completed_updates':5401}]}])
  activations=[]
  class Rpc:
    def __init__(self,*args):pass
    def close(self):pass
    def call(self,method,params):
      if method=='thread/goal/get':return {'goal':next(goals)}
      if method=='thread/read':return {'thread':{'id':watcher.THREAD,'cwd':str(watcher.ROOT)}}
      if method=='thread/goal/set':
        activations.append(params)
        return {'goal':active}
      raise AssertionError(method)
  def queue(rpc,config,events,remote,event_dir):
    assert events==['evaluation_complete:5401']
    assert config['goal_lifecycle_policy']==str(policy)
    event_dir.mkdir()
    return {'delivery':'test acknowledged'}
  monkeypatch.setattr(watcher,'GoalRpc',Rpc)
  monkeypatch.setattr(watcher,'read_remote_state',lambda _,**kwargs:next(snapshots))
  monkeypatch.setattr(watcher,'queue_event_notification',queue)
  monkeypatch.setattr(watcher.subprocess,'check_output',lambda *a,**k:'test CLI')
  monkeypatch.setattr(watcher.time,'sleep',lambda _:None)
  out=tmp_path/'watch'
  monkeypatch.setattr(sys,'argv',['watcher','--remote-state',remote_state,'--output-dir',str(out),
      '--codex','/explicit/native/codex','--event-policy','assessment-or-error',
      '--current-campaign-pointer',str(pointer),'--event-wait-policy',str(policy),
      '--handled-event','evaluation_complete:2001'])
  watcher.main()
  state=json.loads((out/'watcher_state.json').read_text())
  assert state['authorized_pause']==watcher.pause_revision(paused)
  assert state['status']=='delivered_one_shot_event'
  assert state['seen']==['evaluation_complete:2001','evaluation_complete:5401']
  assert state['native_continuation_observed'] is False
  assert activations==[{'threadId':watcher.THREAD,'status':'active','origin':'automatic'}]


def recovered_wait_fixture():
  import scripts.watch_lp_acrl_goal as watcher
  paused={'objective':'approved','status':'paused','createdAt':1,'updatedAt':3,
          'tokenBudget':None,'tokensUsed':7}
  config={'thread_id':watcher.THREAD,'server':watcher.SERVER,'remote_state':'same-state',
      'objective_sha256':hashlib.sha256(b'approved').hexdigest(),
      'current_campaign_pointer':'same-pointer','goal_lifecycle_policy':'same-policy',
      'event_policy':'assessment-or-error','active_goal_events':False,'max_watch_hours':12.,
      'armed_at':'2026-11-13T20:00:00+08:00','run_started':'same-run'}
  state={'status':'armed','authorized_pause':watcher.pause_revision(paused),
      'pid':123,'seen':['evaluation_complete:501'],'started':'original-start'}
  return paused,config,state


def test_reboot_recovery_preserves_pause_seen_events_and_original_watch_deadline():
  import scripts.watch_lp_acrl_goal as watcher
  paused,config,state=recovered_wait_fixture()
  current=config|{'armed_at':'2026-11-13T23:00:00+08:00'}
  recovered,new_state=watcher.recover_event_wait(current,config,state,paused,
      {'started':'same-run'},['evaluation_complete:501'])
  assert recovered['armed_at']==config['armed_at']
  assert new_state['authorized_pause']==state['authorized_pause']
  assert new_state['seen']==['evaluation_complete:501']
  assert new_state['started']=='original-start' and len(new_state['recoveries'])==1
  assert new_state['recoveries'][0]['previous_pid']==123
  assert state['pid']==123 and 'recoveries' not in state


@pytest.mark.parametrize('change',[{'status':'active'},{'updatedAt':4},
    {'objective':'changed'},{'status':'budgetLimited'}])
def test_reboot_does_not_authorize_a_changed_pause_or_goal(change):
  import scripts.watch_lp_acrl_goal as watcher
  paused,config,state=recovered_wait_fixture()
  with pytest.raises(RuntimeError,match='not authorized'):
    watcher.recover_event_wait(config,config,state,paused|change,{'started':'same-run'})


def test_reboot_recovery_rejects_completed_delivery_and_different_server_run():
  import scripts.watch_lp_acrl_goal as watcher
  paused,config,state=recovered_wait_fixture()
  with pytest.raises(RuntimeError,match='undelivered'):
    watcher.recover_event_wait(config,config,state|{'status':'delivered_one_shot_event'},paused,{'started':'same-run'})
  with pytest.raises(RuntimeError,match='different server run'):
    watcher.recover_event_wait(config,config,state,paused,{'started':'another-run'})
  with pytest.raises(RuntimeError,match='configuration differs'):
    watcher.recover_event_wait(config|{'max_watch_hours':24.},config,state,paused,{'started':'same-run'})


def test_actual_recovered_listener_delivers_only_new_event_without_new_pause(monkeypatch,tmp_path):
  import json,sys
  import scripts.watch_lp_acrl_goal as watcher
  from datetime import datetime,timedelta,timezone
  paused,_,state=recovered_wait_fixture()
  policy=tmp_path/'lifecycle.json';pointer=tmp_path/'current.json';out=tmp_path/'wait';out.mkdir()
  remote=watcher.REMOTE_ROOT+'/artifacts/experiment/blind_locomotion_v2/test/state.json'
  policy.write_text(json.dumps({'schema':'blind-locomotion-goal-event-wait-v1',
      'thread_id':watcher.THREAD,'frozen_contract_sha256':'frozen'}))
  pointer.write_text(json.dumps({'remote_state':remote,'objective_sha256':hashlib.sha256(b'approved').hexdigest(),
      'goal_contract_sha256':'frozen','goal_lifecycle_policy':str(policy)}))
  original_arm=(datetime.now(timezone.utc)-timedelta(minutes=10)).isoformat()
  config={'thread_id':watcher.THREAD,'server':watcher.SERVER,'remote_state':remote,
      'objective_sha256':hashlib.sha256(b'approved').hexdigest(),'current_campaign_pointer':str(pointer),
      'goal_lifecycle_policy':str(policy),'event_policy':'assessment-or-error','active_goal_events':False,
      'max_watch_hours':42.,'armed_at':original_arm,'run_started':'same-run'}
  (out/'config.json').write_text(json.dumps(config));(out/'watcher_state.json').write_text(json.dumps(state))
  snapshot={'status':'running','started':'same-run','completed_updates':501,
      'stages':[{'completed_updates':501}],'_watcher_plan_contract_sha256':'frozen',
      '_watcher_process':{'driver_exists':True}}
  snapshots=iter([snapshot,snapshot|{'completed_updates':2001,
      'stages':[{'completed_updates':501},{'completed_updates':2001}]}])
  activations=[]
  class Rpc:
    def __init__(self,*args):pass
    def close(self):pass
    def call(self,method,params):
      if method=='thread/goal/get':return {'goal':paused}
      if method=='thread/read':return {'thread':{'id':watcher.THREAD,'cwd':str(watcher.ROOT)}}
      if method=='thread/goal/set':activations.append(params);return {'goal':paused|{'status':'active'}}
      raise AssertionError(method)
  def queue(rpc,config,events,remote,event_dir):
    assert events==['evaluation_complete:2001'];event_dir.mkdir();return {'delivery':'test acknowledged'}
  monkeypatch.setattr(watcher,'GoalRpc',Rpc)
  monkeypatch.setattr(watcher,'read_remote_state',lambda _,**kw:next(snapshots))
  monkeypatch.setattr(watcher,'queue_event_notification',queue)
  monkeypatch.setattr(watcher,'await_authorized_pause',lambda *a,**k:pytest.fail('Recovery must use the same existing pause'))
  monkeypatch.setattr(watcher.subprocess,'check_output',lambda *a,**kw:'test CLI')
  monkeypatch.setattr(sys,'argv',['watcher','--remote-state',remote,'--output-dir',str(out),
      '--codex','/explicit/native/codex','--event-policy','assessment-or-error',
      '--current-campaign-pointer',str(pointer),'--event-wait-policy',str(policy),'--recover-event-wait'])
  watcher.main()
  recovered=json.loads((out/'watcher_state.json').read_text())
  assert recovered['seen']==['evaluation_complete:501','evaluation_complete:2001']
  assert recovered['status']=='delivered_one_shot_event'
  assert json.loads((out/'config.json').read_text())['armed_at']==original_arm
  assert len(activations)==1


def test_required_evaluation_batch_wakes_after_both_verified_seeds():
  from scripts.watch_lp_acrl_goal import selected_events
  def assessment(seed, digest='same-checkpoint'):
    return {'evaluation_seed':seed,'total_trials':9216,'verified_artifact_count':41,
            'checkpoint':{'sha256':digest}}
  stage={'completed_updates':5401,'assessment':assessment(20261010)}
  state={'status':'running','stages':[stage]}
  seeds=[20261010,20261110]
  assert selected_events(state,'assessment-or-error',required_evaluation_seeds=seeds)==[]
  stage['second_evaluation_seed']=assessment(20261110)
  assert selected_events(state,'assessment-or-error',required_evaluation_seeds=seeds)==['evaluation_complete:5401']
  stage['second_evaluation_seed']=assessment(20261110,'different-checkpoint')
  assert selected_events(state,'assessment-or-error',required_evaluation_seeds=seeds)==[]
  stage['second_evaluation_seed']=assessment(20261110)
  stage['second_evaluation_seed']['verified_artifact_count']=0
  assert selected_events(state,'assessment-or-error',required_evaluation_seeds=seeds)==[]


def test_incomplete_evaluation_batch_does_not_suppress_fault_or_quality_review():
  from scripts.watch_lp_acrl_goal import selected_events
  for status in ('failed','needs_diagnosis','stopped_budget'):
    state={'status':status,'stages':[{'completed_updates':5401,'assessment':{}}]}
    assert selected_events(state,'assessment-or-error',required_evaluation_seeds=[1,2])==['cycle_'+status]


def test_reboot_recovery_preserves_required_assessment_batch():
  import scripts.watch_lp_acrl_goal as watcher
  paused,config,state=recovered_wait_fixture()
  config['required_evaluation_seeds']=[20261010,20261110]
  with pytest.raises(RuntimeError,match='required_evaluation_seeds'):
    watcher.recover_event_wait(config|{'required_evaluation_seeds':[20261010]},config,state,paused,
                              {'started':'same-run'})
  restored,_=watcher.recover_event_wait(config,config,state,paused,{'started':'same-run'})
  assert restored['required_evaluation_seeds']==[20261010,20261110]


@pytest.fixture
def run_real_remote_probe_in_tmp(monkeypatch):
  """Execute the exact Python shipped to SSH, without contacting a server."""
  import shlex
  import subprocess
  import sys
  import scripts.watch_lp_acrl_goal as watcher

  def run(args, *, timeout):
    binary, option, program = shlex.split(args[-1])
    assert binary == '/opt/venv/bin/python' and option == '-c'
    return subprocess.run([sys.executable, '-c', program], capture_output=True,
                          text=True, timeout=timeout)

  monkeypatch.setattr(watcher, 'run_monitored_command', run)


def test_mirror_pair_uses_its_published_launch_plan(tmp_path, run_real_remote_probe_in_tmp):
  import json
  import scripts.watch_lp_acrl_goal as watcher

  path = tmp_path/'state.json'
  path.write_text(json.dumps({'workflow':'single_factor_actor_mirror_pair','status':'running'}))
  # A legacy plan, even if present, must not supply the mirror pair's identity.
  (tmp_path/'plan.json').write_text(json.dumps({'contract_sha256':'legacy-unrelated'}))
  launch = tmp_path/'plan_at_launch.json'
  valid = {'schema':'4.1-preregistered-actor-mirror-off-on-v1','output':str(tmp_path),'contract_sha256':'frozen-pair'}
  launch.write_text(json.dumps(valid))

  result = watcher.read_remote_state(str(path), include_plan_contract=True)
  assert result['_watcher_plan_contract_sha256']=='frozen-pair'
  assert result['_watcher_plan_sha256']==hashlib.sha256(launch.read_bytes()).hexdigest()
  for invalid in (valid|{'output':str(tmp_path/'other')},valid|{'schema':'legacy'}):
    launch.write_text(json.dumps(invalid))
    with pytest.raises(RuntimeError, match='Launch manifest is not bound to this mirror pair'):
      watcher.read_remote_state(str(path), include_plan_contract=True)
  launch.unlink()
  with pytest.raises(RuntimeError, match='plan_at_launch.json'):
    watcher.read_remote_state(str(path), include_plan_contract=True)
  assert watcher.read_remote_state(str(path))['status']=='running'


def test_engineering_candidate_binds_its_launch_plan(tmp_path, run_real_remote_probe_in_tmp):
  import json
  import scripts.watch_lp_acrl_goal as watcher

  state = {'workflow':'command_coverage_prepared_start','status':'running',
           'version':'5.0','candidate':'5.0-coverage','source_root':'/versioned/5.0'}
  path = tmp_path/'state.json'
  path.write_text(json.dumps(state))
  (tmp_path/'plan.json').write_text(json.dumps({'contract_sha256':'unrelated'}))
  launch = tmp_path/'plan_at_launch.json'
  plan = {k:state[k] for k in ('version','candidate','source_root')}
  plan.update(output=str(tmp_path),contract_sha256='revised')
  launch.write_text(json.dumps(plan))
  out = watcher.read_remote_state(str(path),include_plan_contract=True)
  assert out['_watcher_plan_contract_sha256']=='revised'
  assert out['_watcher_plan_sha256']==hashlib.sha256(launch.read_bytes()).hexdigest()
  for k in ('version','candidate','source_root','output'):
    launch.write_text(json.dumps(plan|{k:'different'}))
    with pytest.raises(RuntimeError,match='not bound to this engineering campaign'):
      watcher.read_remote_state(str(path),include_plan_contract=True)


def test_ordinary_campaign_still_requires_its_native_plan(tmp_path, run_real_remote_probe_in_tmp):
  import json
  import scripts.watch_lp_acrl_goal as watcher

  path = tmp_path/'state.json'
  path.write_text(json.dumps({'status':'running'}))
  (tmp_path/'plan_at_launch.json').write_text(json.dumps({'contract_sha256':'unrelated-newer-plan'}))
  with pytest.raises(RuntimeError, match='plan.json'):
    watcher.read_remote_state(str(path), include_plan_contract=True)
  (tmp_path/'plan.json').write_text(json.dumps({'contract_sha256':'frozen-original'}))
  assert watcher.read_remote_state(str(path), include_plan_contract=True)['_watcher_plan_contract_sha256']=='frozen-original'


@pytest.mark.parametrize('current_status,driver,remote_digest,ready', [
    ('running', True, 'frozen', True), ('running', True, 'different', False),
    ('running', False, 'frozen', False), ('needs_diagnosis', True, 'frozen', False),
])
def test_pause_preflight_requires_live_bound_run(monkeypatch,tmp_path,current_status,driver,remote_digest,ready):
  import json
  import sys
  import scripts.watch_lp_acrl_goal as watcher

  remote=watcher.REMOTE_ROOT+'/artifacts/experiment/blind_locomotion_v2/test/state.json'
  goal={'objective':'approved','status':'active','createdAt':1,'updatedAt':2,'tokenBudget':None}
  policy,pointer,output=(tmp_path/'lifecycle.json',tmp_path/'current_campaign.json',tmp_path/'preflight')
  policy.write_text(json.dumps({'schema':'blind-locomotion-goal-event-wait-v1',
    'thread_id':watcher.THREAD,'frozen_contract_sha256':'frozen'}))
  pointer.write_text(json.dumps({'remote_state':remote,'objective_sha256':hashlib.sha256(b'approved').hexdigest(),
    'goal_contract_sha256':'frozen','goal_lifecycle_policy':str(policy)}))
  class ReadOnlyRpc:
    def __init__(self,*_):pass
    def close(self):pass
    def call(self,method,params):
      if method=='thread/goal/get': return {'goal':goal}
      if method=='thread/read': return {'thread':{'id':watcher.THREAD,'cwd':str(watcher.ROOT)}}
      pytest.fail('Preflight cannot queue messages or change the goal')
  def state(path,*,include_plan_contract=False):
    assert path==remote and include_plan_contract
    return {'status':current_status,'started':'fixed-run','completed_updates':0,'stages':[],
      '_watcher_plan_contract_sha256':remote_digest,'_watcher_plan_sha256':'pinned-launch-digest',
      '_watcher_process':{'driver_exists':driver}}
  monkeypatch.setattr(watcher,'GoalRpc',ReadOnlyRpc)
  monkeypatch.setattr(watcher,'read_remote_state',state)
  monkeypatch.setattr(watcher.subprocess,'check_output',lambda *a,**kw:'test CLI')
  monkeypatch.setattr(sys,'argv',['watcher','--remote-state',remote,'--output-dir',str(output),
      '--codex','/explicit/native/codex','--event-policy','assessment-or-error','--preflight-only',
      '--current-campaign-pointer',str(pointer),'--event-wait-policy',str(policy)])
  if ready:
    watcher.main()
    recorded=json.loads((output/'preflight.json').read_text())
    assert recorded['run_started']=='fixed-run'
    assert recorded['run_plan_sha256']=='pinned-launch-digest'
  else:
    with pytest.raises(RuntimeError,match='Cannot wait for an unhealthy or unassessed campaign'):
      watcher.main()
    assert not (output/'preflight.json').exists()
  assert not (output/'watcher_state.json').exists()


def test_recovery_preserves_the_published_plan_at_pause():
  import scripts.watch_lp_acrl_goal as watcher

  paused,config,state=recovered_wait_fixture()
  config['run_plan_sha256']='exact-plan-at-pause'
  remote={'started':'same-run','_watcher_plan_sha256':'exact-plan-at-pause'}
  restored,_=watcher.recover_event_wait(config,config,state,paused,remote)
  assert restored['run_plan_sha256']==config['run_plan_sha256']
  with pytest.raises(RuntimeError,match='launch plan differs'):
    watcher.recover_event_wait(config,config,state,paused,remote|{'_watcher_plan_sha256':'changed'})


def test_repeatability_listener_binds_the_exact_frozen_contract(tmp_path, run_real_remote_probe_in_tmp):
  import json
  import scripts.watch_lp_acrl_goal as watcher

  run = tmp_path/'diagnosis'
  run.mkdir()
  parent = str(tmp_path/'campaign_4_1_mirror_pair/state.json')
  config = tmp_path/'goal_contract.json'
  config.write_text('{"freeze":true}')
  goal_sha = hashlib.sha256(config.read_bytes()).hexdigest()
  state = {'workflow':'frozen_tracking_repeatability', 'status':'running',
           'source_root':'/release/4.1', 'parent_state':parent, 'parent_result_sha256':'exact-result'}
  path = run/'state.json'
  path.write_text(json.dumps(state))
  plan = {'schema':'him-frozen-tracking-repeatability-v1', 'output_dir':str(run),
          'source_root':state['source_root'], 'parent_state':parent, 'parent_result_sha256':'exact-result',
          'immutable_inputs':{str(config):goal_sha}}
  (run/'plan.json').write_text(json.dumps(plan))
  observed = watcher.read_remote_state(str(path), include_plan_contract=True)
  assert observed['_watcher_plan_contract_sha256'] == goal_sha
  assert watcher.selected_events(observed, 'assessment-or-error') == []
  path.write_text(json.dumps(state|{'status':'needs_diagnosis'}))
  assert watcher.selected_events(watcher.read_remote_state(str(path)), 'assessment-or-error') == ['cycle_needs_diagnosis']
  path.write_text(json.dumps(state|{'status':'user_hold'}))
  assert watcher.read_remote_state(str(path))['_watcher_process']['user_hold']
  config.write_text('{"freeze":false}')
  with pytest.raises(RuntimeError, match='Repeatability plan is not bound'):
    watcher.read_remote_state(str(path), include_plan_contract=True)
