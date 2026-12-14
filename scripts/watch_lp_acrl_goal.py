"""Local, event-driven wake-up for the user-authorized Codex goal.

This process never runs simulation and never holds an LLM open while training.
It polls one remote JSON state file and uses the installed, schema-verified Codex
app-server queue/goal APIs only for new stage/error events. It does not acquire a
second thread writer or launch an independent model turn.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import selectors
import shlex
import signal
import subprocess
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
THREAD='01a16836-f698-7a33-b4b5-6c4d9d575b59'
SERVER='runner-29155727'
REMOTE_ROOT='/XYFS02/HDD_POOL/sysu_pww/sysu_pww_2/jxchen/himloco'
TERMINAL={'failed','needs_diagnosis','complete_target_met','complete_budget_exhausted','stopped_budget','paused_user','stopped_user'}
AUTHORIZED_EXPERIMENT_ROOTS = (
  REMOTE_ROOT+'/artifacts/experiment/lp_acrl_target10001/',
  REMOTE_ROOT+'/artifacts/experiment/blind_locomotion_v2/',
)


def validate_remote_state_path(path):
  """Accept only the two explicitly user-authorized experiment trees."""
  if not isinstance(path,str) or '..' in PurePosixPath(path).parts:
    raise ValueError('Relative traversal is not an authorized experiment state')
  if not any(path.startswith(prefix) for prefix in AUTHORIZED_EXPERIMENT_ROOTS):
    raise ValueError('Only explicitly authorized experiment state roots are accepted')
  return path



def now():return datetime.now(ZoneInfo('America/New_York')).isoformat()


def write(path,value):
  temp=path.with_suffix(path.suffix+'.tmp')
  temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');temp.replace(path)


class RpcError(RuntimeError):
  def __init__(self, method, error):
    self.code = error.get('code')
    self.message = error.get('message', '')
    super().__init__(f'{method}: {error}')


class GoalRpc:
  def __init__(self,codex):
    self.process=subprocess.Popen([codex,'app-server','--listen','stdio://'],
      stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
    self.selector=selectors.DefaultSelector();self.selector.register(self.process.stdout,selectors.EVENT_READ)
    self.buffer=b'';self.sequence=0
    self.call('initialize',{'clientInfo':{'name':'himloco-stage-wakeup','version':'1'},
                           'capabilities':{'experimentalApi':True}})
    self.send({'method':'initialized','params':{}})

  def send(self,value):
    self.process.stdin.write((json.dumps(value)+'\n').encode());self.process.stdin.flush()

  def call(self,method,params):
    self.sequence+=1;seq=self.sequence
    self.send({'id':seq,'method':method,'params':params})
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
      while b'\n' in self.buffer:
        line,self.buffer=self.buffer.split(b'\n',1)
        if not line:continue
        value=json.loads(line)
        if value.get('id')!=seq:continue
        if 'error' in value:raise RpcError(method, value['error'])
        return value['result']
      if self.selector.select(timeout=1):
        data=os.read(self.process.stdout.fileno(),65536)
        if not data:raise RuntimeError('Codex app-server disconnected')
        self.buffer+=data
    raise TimeoutError(method)

  def close(self):
    self.process.terminate()
    try:self.process.wait(timeout=5)
    except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
    self.selector.close()


def run_monitored_command(command, *, timeout):
  """Bound a local SSH process *and* its ProxyCommand descendants.

  subprocess.run(timeout=...) kills only the direct child. SSH proxy processes
  can otherwise survive every failed poll and accumulate indefinitely.
  """
  child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                         text=True,start_new_session=True)
  try:
    stdout,stderr=child.communicate(timeout=timeout)
  except subprocess.TimeoutExpired as error:
    try:os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    try:stdout,stderr=child.communicate(timeout=2)
    except subprocess.TimeoutExpired:
      try:os.killpg(child.pid,signal.SIGKILL)
      except ProcessLookupError:pass
      stdout,stderr=child.communicate()
    raise subprocess.TimeoutExpired(command,timeout,output=stdout,stderr=stderr) from error
  return subprocess.CompletedProcess(command,child.returncode,stdout,stderr)


def read_remote_state(path, *, include_plan_contract=False):
  # The state file alone is not liveness evidence. Observe the exact driver PID
  # in the same read-only SSH query; never mutate the server's state or restart.
  probe = ('import hashlib,json,pathlib; '
    + 'state_path=pathlib.Path('+repr(path)+'); s=json.loads(state_path.read_text()); '
    + 'pid=s.get("driver_pid"); '
    + 'valid=isinstance(pid,int) and not isinstance(pid,bool) and pid>0; '
    + 'p=pathlib.Path("/proc")/str(pid)/"cmdline"; '
    + 's["_watcher_process"]={"driver_pid":pid,"driver_exists":p.exists() if valid else None, '
    + '"user_hold":any((d/n).exists() for d in (state_path.parent,state_path.parent.parent) for n in ("PAUSE","STOP"))}\n'
    + 'repeatability = s.get("workflow") == "frozen_tracking_repeatability"\n'
    + 'if repeatability and s.get("status") == "user_hold": s["_watcher_process"]["user_hold"] = True\n')
  if include_plan_contract:
    # These are the producers' declared publication paths, not a search for a
    # nearby file which happens to contain a contract digest.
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
  probe += 'print(json.dumps(s))'
  result=run_monitored_command(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',
    '-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2',SERVER,'/opt/venv/bin/python -c '+shlex.quote(probe)],timeout=30)
  if result.returncode:
    raise RuntimeError(f'SSH state read exited {result.returncode}: {result.stderr[-300:]}')
  return json.loads(result.stdout)


def validate_handled_events(remote, handled):
  available=pending_events(remote)
  if len(set(handled)) != len(handled):
    raise ValueError('Handled events must not be duplicated')
  missing=[event for event in handled if event not in available]
  if missing:
    raise ValueError(f'Handled events are not present in the current remote snapshot: {missing}')
  return list(handled)


def pending_events(state):
  events=[]
  if state.get('preflight_complete'):events.append('preflight_complete')
  if state.get('startup_verified'):events.append('clean_run_startup_verified')
  count=state.get('completed_updates',0)
  if isinstance(count,int) and count>0:events.append(f'training_complete:{count}')
  for s in state.get('stages',[]):
    events.append(f'evaluation_complete:{int(s["completed_updates"])}')
  if state.get('status') in TERMINAL:
    events.append('cycle_'+state['status'])
  elif state.get('_watcher_process',{}).get('driver_exists') is False:
    events.append('cycle_driver_missing')
  return events


def selected_events(state, policy='all', *, required_evaluation_seeds=()):
  if policy not in ('all','assessment-or-error'):
    raise ValueError('Unknown notification policy: '+policy)
  if state['status'] in ('paused_user','stopped_user') or state.get('_watcher_process',{}).get('user_hold'):
    return []  # A manual hold is not a fault or permission to reactivate.
  events=pending_events(state)
  if required_evaluation_seeds:
    complete=set()
    for stage in state.get('stages',[]):
      records=[stage.get('assessment',{}),stage.get('second_evaluation_seed',{})]
      matched=[r for r in records if r.get('evaluation_seed') in required_evaluation_seeds
               and r.get('total_trials',0)>0 and r.get('verified_artifact_count',0)>0]
      seeds={r['evaluation_seed'] for r in matched}
      hashes={r.get('checkpoint',{}).get('sha256') for r in matched}
      if seeds==set(required_evaluation_seeds) and len(hashes)==1 and all(hashes):
        complete.add(f'evaluation_complete:{int(stage["completed_updates"])}')
    events=[event for event in events if not event.startswith('evaluation_complete:') or event in complete]
  if policy=='all':return events
  return [event for event in events if event.startswith(('evaluation_complete:', 'cycle_'))]


def current_campaign_matches(pointer, remote_state):
  return pointer is None or json.loads(Path(pointer).read_text())['remote_state']==remote_state


def pause_revision(goal):
  return {key:goal[key] for key in ('createdAt','updatedAt','tokenBudget')}


def watch_stop_reason(config):
  if not current_campaign_matches(config['current_campaign_pointer'],config['remote_state']):
    return 'disarmed_superseded'
  if config.get('manual_goal_hold') and Path(config['manual_goal_hold']).exists():
    return 'disarmed_user_hold'
  return None


def await_authorized_pause(rpc, config, initial_goal):
  """Bind the handoff pause within the listener's original wall-clock window.

  Preparing evidence can take longer than two minutes. A short independent
  arming timer previously let a healthy service exit seconds before the native
  pause. Waiting and armed observation now share ONE declared watch deadline;
  neither starts a fresh budget. Manual holds and pointer/goal changes still
  disarm immediately, and no pause or continuation is fabricated here.
  """
  deadline=datetime.fromisoformat(config['armed_at']).timestamp()+config['max_watch_hours']*3600
  while time.time()<deadline:
    if (reason:=watch_stop_reason(config)) is not None:
      return None,reason
    goal=rpc.call('thread/goal/get',{'threadId':THREAD})['goal']
    allowed,reason=may_resume(goal,config['objective_sha256'])
    if not goal or reason=='objective_changed' or goal['createdAt']!=initial_goal['createdAt']:
      return None,'disarmed_goal_changed'
    if allowed and goal['updatedAt']>=initial_goal['updatedAt']:
      return pause_revision(goal),'armed'
    if goal['status']!='active':
      return None,'disarmed_'+reason
    time.sleep(2)
  return None,'disarmed_watch_budget'


def may_resume(goal,objective_sha, *, active_goal_events=False, authorized_pause=None):
  if not goal:return False,'goal_missing'
  if hashlib.sha256(goal['objective'].encode()).hexdigest()!=objective_sha:
    return False,'objective_changed'
  if active_goal_events:
    return (goal['status']=='active', 'authorized_active_goal_event' if goal['status']=='active' else 'goal_'+goal['status'])
  if goal['status']=='paused':
    if authorized_pause is not None:
      if pause_revision(goal)!=authorized_pause:
        return False,'goal_pause_changed'
      if goal['tokenBudget'] is not None and goal['tokensUsed']>=goal['tokenBudget']:
        return False,'goal_budgetLimited'
    return True,'user_authorized_event_resume'
  # In particular, never override a usage/token budget stop, completion, or an
  # active user turn. Events remain pending until the goal is explicitly paused.
  return False,'goal_'+goal['status']


def recover_event_wait(config, stored_config, stored_state, goal, remote, handled=()):
  """Recover the same authorized pause after a local process loss or reboot.

  This does not authorize a new pause or reset the listener's wall deadline.
  A completed delivery is never rearmed, and a newer manual pause is distinct.
  """
  if stored_state.get('status') != 'armed' or not stored_state.get('authorized_pause'):
    raise RuntimeError('Only an armed, undelivered event wait can be recovered')
  for key in ('thread_id', 'server', 'remote_state', 'objective_sha256',
              'current_campaign_pointer', 'goal_lifecycle_policy', 'event_policy',
              'active_goal_events', 'max_watch_hours'):
    if stored_config.get(key) != config.get(key):
      raise RuntimeError('Recovered event wait configuration differs: ' + key)
  if stored_config.get('required_evaluation_seeds',[]) != config.get('required_evaluation_seeds',[]):
    raise RuntimeError('Recovered event wait configuration differs: required_evaluation_seeds')
  if ('run_plan_sha256' in stored_config
      and stored_config['run_plan_sha256'] != remote.get('_watcher_plan_sha256')):
    raise RuntimeError('Recovered server launch plan differs from the plan at pause')
  allowed, reason = may_resume(goal, config['objective_sha256'],
                              authorized_pause=stored_state['authorized_pause'])
  if not allowed:
    raise RuntimeError('Recovered event wait is not authorized: ' + reason)
  if not stored_config.get('run_started') or remote.get('started') != stored_config['run_started']:
    raise RuntimeError('Recovered event wait belongs to a different server run')
  recovered_config = dict(config, armed_at=stored_config['armed_at'],
      run_started=stored_config['run_started'])
  recovered_state = dict(stored_state, pid=os.getpid(), connection_errors=0,
      seen=list(dict.fromkeys([*stored_state['seen'], *handled])))
  recovered_state['recoveries'] = [*stored_state.get('recoveries', []), {
      'time': now(), 'previous_pid': stored_state.get('pid'),
      'previous_poll': stored_state.get('last_poll'),
      'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}]
  return recovered_config, recovered_state


def recover_active_event_watch(config, stored_config, stored_state, goal, remote):
  """Resume only the same active read-only notification; never reactivate a Goal."""
  identity=('thread_id','server','remote_state','objective_sha256','goal_created_at',
            'current_campaign_pointer','goal_lifecycle_policy','manual_goal_hold',
            'event_policy','required_evaluation_seeds','poll_seconds','max_watch_hours','run_started')
  if (stored_state.get('status')!='armed' or stored_config.get('active_goal_events') is not True
      or not config.get('run_started') or any(config.get(k)!=stored_config.get(k) for k in identity)
      or remote.get('started')!=stored_config.get('run_started')):
    raise RuntimeError('No exact previous active notification/run to recover')
  if not may_resume(goal,config['objective_sha256'],active_goal_events=True)[0] or watch_stop_reason(config):
    raise RuntimeError('Native goal is not actively accepting this notification')
  original_arm=stored_config['armed_at']
  if time.time()>datetime.fromisoformat(original_arm).timestamp()+config['max_watch_hours']*3600:
    raise RuntimeError('Original active notification deadline has passed')
  return {**config,'armed_at':original_arm}, {**stored_state,'pid':os.getpid(),'recovered_active_at':now()}


def validate_thread_metadata(thread):
  """The client must address this exact thread and checkout before arming."""
  if thread.get('id') != THREAD:
    raise RuntimeError('Codex client returned a different thread')
  cwd = thread.get('cwd')
  if not cwd or Path(cwd).resolve() != ROOT.resolve():
    raise RuntimeError('Codex thread working directory differs from this checkout')
  return {'id': thread['id'], 'cwd': cwd}


def activate_for_event(rpc, goal, objective_sha, *, active_goal_events=False,
                       authorized_pause=None, stop_reason=None):
  """Reactivate the native goal without acquiring the IDE's thread writer.

  A paused goal can still belong to a live IDE thread. thread/resume requests
  exclusive ownership and can therefore wait forever even when no model runs.
  Goal metadata operations do not require that ownership. API acceptance alone
  is not evidence that the owning application actually continued the goal; the
  next real continuation must write the separate observation receipt.
  """
  allowed, reason = may_resume(goal, objective_sha, active_goal_events=active_goal_events,
                               authorized_pause=authorized_pause)
  if not allowed:
    return False, reason
  thread = rpc.call('thread/read', {'threadId': THREAD, 'includeTurns': False})['thread']
  validate_thread_metadata(thread)
  if active_goal_events or authorized_pause is not None:
    # Queueing is not a lock: re-read the goal immediately before activation.
    fresh=rpc.call('thread/goal/get', {'threadId':THREAD})['goal']
    allowed,reason=may_resume(fresh,objective_sha,active_goal_events=active_goal_events,
                              authorized_pause=authorized_pause)
    if not allowed or active_goal_events:
      return allowed,reason
  if stop_reason is not None and (reason_to_stop:=stop_reason()) is not None:
    return False,reason_to_stop
  updated = rpc.call('thread/goal/set', {'threadId': THREAD, 'status': 'active', 'origin': 'automatic'})['goal']
  if updated['status'] != 'active':
    raise RuntimeError('Goal activation was not accepted')
  return True, reason


def event_key(config, events, remote):
  identity = {'remote_state': config['remote_state'],
              'objective_sha256': config['objective_sha256'],
              'run_started': remote.get('started'), 'events': list(events)}
  return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def queue_event_notification(rpc, config, events, remote, event_dir):
  """Persist an explicitly automatic native notification, never start a turn.

  A queue acknowledgement and an active goal are transport evidence only. The
  owning application must produce continuation_observed.json on a later turn.
  Retries reuse a stable message identity and a durable delivery record. Other
  queued user messages are neither deleted nor started by this process.
  """
  event_dir = Path(event_dir).resolve()
  event_dir.mkdir(parents=True, exist_ok=True)
  key = event_key(config, events, remote)
  client_id = 'himloco-stage-event-' + key[:32]
  record_path = event_dir / 'queue_delivery.json'
  if record_path.exists():
    record = json.loads(record_path.read_text())
    if record['client_user_message_id'] != client_id:
      raise RuntimeError('Existing queue delivery belongs to another event')
    return record
  text = ('[自动事件通知；不是新的用户指令]\n'
          '本通知来自用户已授权的训练阶段完成/报错自动恢复机制；不是第二个模型进程。\n'
          f'事件：{", ".join(events)}\n'
          f'服务器状态：{SERVER}:{config["remote_state"]}\n'
          + (f'活动流水线指针：{config["current_campaign_pointer"]}；先核对此指针，旧尝试事件不代表最新流水线失败。\n' if config.get('current_campaign_pointer') else '') +
          (f'Goal 等候契约：{config["goal_lifecycle_policy"]}；处理完事件后按契约判断是否重新等候。\n' if config.get('goal_lifecycle_policy') else '') +
          f'本地通知证据：{event_dir}\n'
          '请先读取当前goal和服务器实际state，检查已有训练/评测进程；不要重复启动训练。'
          '禁止使用本地GPU，不绕过数值诊断或依赖指纹门槛。\n'
          '若当前线程确实因该事件续接，请记录真实时间、线程和本通知路径到 '
          f'{event_dir / "continuation_observed.json"}；不要将API接受通知误称为已观察到续接。')
  cursor = None
  matching = []
  while True:
    params = {'threadId': THREAD, 'limit': 100}
    if cursor is not None:
      params['cursor'] = cursor
    page = rpc.call('thread/queue/list', params)
    matching.extend(item for item in page['data'] if item['clientUserMessageId'] == client_id)
    cursor = page.get('nextCursor')
    if cursor is None:
      break
  if len(matching) > 1:
    raise RuntimeError('Duplicate native queue identities require inspection')
  if matching:
    item = matching[0]
    if len(item['input']) != 1 or item['input'][0].get('text') != text:
      raise RuntimeError('Existing queue event content does not match its identity')
  else:
    item = rpc.call('thread/queue/add', {'threadId': THREAD,
      'clientUserMessageId': client_id, 'input': [{'type': 'text', 'text': text}]})['queuedSubmission']
    if item.get('clientUserMessageId') != client_id:
      raise RuntimeError('Native queue acknowledged a different event')
  record = {'client_user_message_id': client_id, 'queued_submission_id': item['id'],
            'delivery': 'native queue acknowledged; no queue/start or thread/resume',
            'native_continuation_observed': False}
  write(record_path, record)
  return record


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--remote-state',required=True)
  p.add_argument('--output-dir',type=Path,required=True)
  p.add_argument('--codex',required=True,help='Explicit compatible CLI path; use the active IDE client version')
  p.add_argument('--poll-seconds',type=int,default=60)
  p.add_argument('--event-policy',choices=('all','assessment-or-error'),default='all',
    help='assessment-or-error wakes only for complete assessments or terminal/driver-loss events')
  p.add_argument('--preflight-only',action='store_true')
  p.add_argument('--recover-event-wait',action='store_true',
    help='Recover this directory’s existing armed pause after reboot; retain the pause identity and original watch deadline')
  p.add_argument('--recover-active-event-watch',action='store_true',
    help='Reattach a read-only active one-shot watch to the exact original run without changing Goal state')
  p.add_argument('--current-campaign-pointer',type=Path,help='Durable pointer used to distinguish superseded admission attempts')
  p.add_argument('--active-goal-events',action='store_true',help='Queue for matching active goal only; never undo a user pause')
  p.add_argument('--event-wait-policy',type=Path,
                 help='One-shot listener for this explicitly authorized active-to-paused handoff')
  p.add_argument('--max-watch-hours',type=float,default=42.)
  p.add_argument('--one-shot',action='store_true',help='Exit after acknowledging one real event batch')
  p.add_argument('--required-evaluation-seed',type=int,action='append',default=[],
                 help='Wait for the complete verified assessment batch for these seeds; faults still wake immediately')
  p.add_argument('--handled-event',action='append',default=[],
                 help='Explicit already-inspected event in the current remote state; no blanket event suppression')
  a=p.parse_args()
  if len(set(a.required_evaluation_seed))!=len(a.required_evaluation_seed):
    p.error('Required evaluation seeds must not be duplicated')
  a.required_evaluation_seed.sort()
  if a.poll_seconds<30:raise ValueError('Use at least a 30-second polling interval')
  if a.event_wait_policy and (a.active_goal_events or not a.current_campaign_pointer or a.event_policy!='assessment-or-error'):
    p.error('--event-wait-policy requires an active campaign pointer and assessment-or-error, without --active-goal-events')
  if a.recover_event_wait and not a.event_wait_policy:
    p.error('--recover-event-wait requires --event-wait-policy')
  if a.recover_active_event_watch and not (a.active_goal_events and a.one_shot and a.current_campaign_pointer):
    p.error('--recover-active-event-watch requires an active, pointer-bound, one-shot notification')
  recovering=a.recover_event_wait or a.recover_active_event_watch
  validate_remote_state_path(a.remote_state)
  a.output_dir.mkdir(parents=True,exist_ok=True)
  stored_state=None
  if recovering:
    stored_state=json.loads((a.output_dir/'watcher_state.json').read_text())
    if stored_state.get('status', '').startswith(('delivered_', 'disarmed_')):
      print('Event wait already finished; no delivery or rearming: '+stored_state['status'],flush=True)
      return
  rpc=GoalRpc(a.codex)
  try:
    goal=rpc.call('thread/goal/get',{'threadId':THREAD})['goal']
    thread=validate_thread_metadata(rpc.call('thread/read',{'threadId':THREAD,'includeTurns':False})['thread'])
  finally:rpc.close()
  if goal is None:raise RuntimeError('The current thread has no goal')
  config={'thread_id':THREAD,'server':SERVER,'remote_state':a.remote_state,
          'objective_sha256':hashlib.sha256(goal['objective'].encode()).hexdigest(),
          'codex':a.codex,'codex_version':subprocess.check_output([a.codex,'--version'],text=True).strip(),
          'current_campaign_pointer':str(a.current_campaign_pointer.resolve()) if a.current_campaign_pointer else None,
          'active_goal_events':a.active_goal_events,'max_watch_hours':a.max_watch_hours,
          'required_evaluation_seeds':a.required_evaluation_seed,
          'poll_seconds':a.poll_seconds,'event_policy':a.event_policy,'armed_at':now(),
          'preflight_goal_status':goal['status'],'preflight_thread':thread,
          'resume_method':('thread/queue/add for matching active goal; no status overwrite' if a.active_goal_events else 'thread/queue/add + thread/goal/set(origin=automatic); no second writer'),
          'tested':'Live goal and matching thread metadata read; native continuation still needs a real event verification'}
  # Active notifications may use the same local manual hold and lifecycle
  # context without binding to, changing, or undoing any native goal pause.
  pointer=(json.loads(a.current_campaign_pointer.read_text())
           if a.current_campaign_pointer and (a.event_wait_policy or a.active_goal_events) else {})
  active_policy=pointer.get('goal_lifecycle_policy') if a.active_goal_events else None
  if a.event_wait_policy or active_policy:
    policy_path=Path(a.event_wait_policy or active_policy).resolve()
    policy=json.loads(policy_path.read_text())
    if (policy['schema']!='blind-locomotion-goal-event-wait-v1' or policy['thread_id']!=THREAD
        or pointer['objective_sha256']!=config['objective_sha256']
        or pointer['goal_contract_sha256']!=policy['frozen_contract_sha256']
        or Path(pointer['goal_lifecycle_policy']).resolve()!=policy_path):
      raise RuntimeError('Event wait policy does not match the current goal and campaign')
    config.update(goal_lifecycle_policy=str(policy_path),
                  manual_goal_hold=str(policy_path.parent/'MANUAL_GOAL_HOLD'))
    if (not a.recover_event_wait and goal['status']!='active') or (reason:=watch_stop_reason(config)) is not None:
      raise RuntimeError('Event wait requires a matching active goal without a manual hold')
    if a.event_wait_policy:
      a.one_shot=True
  active_remote=None
  if active_policy:
    active_remote=read_remote_state(a.remote_state)
    if not active_remote.get('started') or active_remote.get('_watcher_process',{}).get('user_hold'):
      raise RuntimeError('Active listener requires a unique server run without a hold')
    config['run_started']=active_remote['started']
    config['goal_created_at']=goal['createdAt']
  remote = active_remote
  handled = []
  if a.event_wait_policy:
    remote=read_remote_state(a.remote_state,include_plan_contract=True)
    handled=validate_handled_events(remote,a.handled_event) if a.handled_event else []
    if (plan_digest:=remote.get('_watcher_plan_sha256')) is not None:
      config['run_plan_sha256']=plan_digest
    if not a.recover_event_wait:
      process=remote.get('_watcher_process',{})
      pending=set(selected_events(remote,a.event_policy,required_evaluation_seeds=a.required_evaluation_seed))-set(handled)
      if (remote['status']!='running' or process.get('driver_exists') is not True
          or process.get('user_hold') or pending or not remote.get('started')
          or remote['_watcher_plan_contract_sha256']!=policy['frozen_contract_sha256']):
        raise RuntimeError(f'Cannot wait for an unhealthy or unassessed campaign (pending events: {sorted(pending)})')
      config['run_started']=remote['started']
      config['tested']='Native goal, live driver and frozen server plan verified; no event delivered by preflight'
  if a.preflight_only and not recovering:
    write(a.output_dir/'preflight.json',config);print(json.dumps(config,indent=2));return
  if (a.output_dir/'watcher_state.json').exists() and not recovering:
    raise FileExistsError('An existing watcher state must be inspected, not overwritten')
  if not a.event_wait_policy and a.handled_event:
    remote=active_remote or read_remote_state(a.remote_state)
    handled=validate_handled_events(remote,a.handled_event)
  if a.recover_event_wait:
    if remote['_watcher_plan_contract_sha256']!=policy['frozen_contract_sha256']:
      raise RuntimeError('Recovered server plan differs from the frozen goal contract')
    config,state=recover_event_wait(config,json.loads((a.output_dir/'config.json').read_text()),
        stored_state,goal,remote,handled)
    if a.preflight_only:
      write(a.output_dir/'recovery_preflight.json',config)
      print(json.dumps(config,indent=2));return
    write(a.output_dir/('recovery_'+str(time.time_ns())+'.json'),
        {'previous_state':stored_state,'recovered_state':state,'time':now()})
  elif a.recover_active_event_watch:
    config,state=recover_active_event_watch(config,json.loads((a.output_dir/'config.json').read_text()),
        stored_state,goal,remote)
    if a.preflight_only:
      write(a.output_dir/'recovery_preflight.json',config);print(json.dumps(config,indent=2));return
    write(a.output_dir/('active_recovery_'+str(time.time_ns())+'.json'),
        {'previous_state':stored_state,'recovered_state':state,'time':now()})
  else:
    # Keep the arm-time audit independent from the mutable delivery history.
    state={'status':'awaiting_goal_pause' if a.event_wait_policy else 'armed',
           'pid':os.getpid(),'seen':list(handled),'started':now(),'connection_errors':0}
    if handled:
      state['explicitly_handled_at_arm']={'events':list(handled),'time':now()}
  write(a.output_dir/'config.json',config)
  write(a.output_dir/'watcher_state.json',state)
  authorized_pause=state.get('authorized_pause') if a.recover_event_wait else None
  if a.event_wait_policy and not a.recover_event_wait:
    rpc=GoalRpc(a.codex)
    try:
      authorized_pause,status=await_authorized_pause(rpc,config,goal)
    except (OSError,RpcError,RuntimeError) as error:
      state.update(status='native_handoff_failed',last_error=str(error),finished=now())
      write(a.output_dir/'watcher_state.json',state)
      raise
    finally:rpc.close()
    if authorized_pause is None:
      state.update(status=status,finished=now())
      write(a.output_dir/'watcher_state.json',state);return
    state.update(status='armed',authorized_pause=authorized_pause,pause_observed_at=now())
    write(a.output_dir/'watcher_state.json',state)
  print(f'{now()} armed; no LLM is running during the wait',flush=True)
  watch_deadline=datetime.fromisoformat(config['armed_at']).timestamp()+config['max_watch_hours']*3600
  while True:
    if time.time() > watch_deadline:
      state.update(status='disarmed_watch_budget',finished=now());write(a.output_dir/'watcher_state.json',state);return
    try:
      if (reason:=watch_stop_reason(config)) is not None:
        state.update(status=reason,finished=now());write(a.output_dir/'watcher_state.json',state);return
      remote=read_remote_state(a.remote_state)
      if config.get('run_started') and remote.get('started')!=config['run_started']:
        state.update(status='disarmed_superseded_run',finished=now());write(a.output_dir/'watcher_state.json',state);return
      state['connection_errors']=0
      events=[event for event in selected_events(remote,a.event_policy,required_evaluation_seeds=a.required_evaluation_seed) if event not in state['seen']]
      state.update(last_poll=now(),remote_status=remote['status'],remote_stage=remote.get('stage'))
      if remote['status'] in ('paused_user','stopped_user') or (a.event_wait_policy and remote.get('_watcher_process',{}).get('user_hold')):
        state.update(status='disarmed_user_hold',finished=now());write(a.output_dir/'watcher_state.json',state);return
      if events:
        rpc=GoalRpc(a.codex)
        try:
          goal=rpc.call('thread/goal/get',{'threadId':THREAD})['goal']
          allowed,reason=may_resume(goal,config['objective_sha256'],active_goal_events=a.active_goal_events,
                                    authorized_pause=authorized_pause)
          if allowed and (reason_to_stop:=watch_stop_reason(config)) is not None:
            allowed,reason=False,reason_to_stop
          if allowed:
            validate_thread_metadata(rpc.call('thread/read',{'threadId':THREAD,'includeTurns':False})['thread'])
            event_dir=a.output_dir/('wake_'+event_key(config,events,remote)[:20])
            delivery=queue_event_notification(rpc,config,events,remote,event_dir)
            allowed,reason=activate_for_event(rpc,goal,config['objective_sha256'],active_goal_events=a.active_goal_events,
                                              authorized_pause=authorized_pause,
                                              stop_reason=(lambda:watch_stop_reason(config)) if a.event_wait_policy else None)
          state['goal_status']=reason
          if reason in ('objective_changed','goal_missing','goal_complete','disarmed_user_hold','disarmed_superseded') or (not allowed and (a.event_wait_policy or a.active_goal_events)):
            state.update(status='disarmed',finished=now());write(a.output_dir/'watcher_state.json',state);return
        finally:rpc.close()
        if allowed:
          write(event_dir/'event.json',{'events':events,'time':now(),'remote_state':remote,
            'delivery':delivery, 'goal_activation_accepted':not a.active_goal_events, 'active_goal_verified':a.active_goal_events,
            'native_continuation_observed':False})
          state['seen']+=events
          state.update(status='armed',last_resume=now(),last_delivered_events=events,
                       resume_method='native queue; existing active goal verified' if a.active_goal_events else 'native queue + automatic goal activation',last_event_dir=str(event_dir),
                       native_continuation_observed=False)
          print(f'{now()} native notification accepted for {events}; active goal verified; continuation not yet observed',flush=True)
          if remote['status'] in TERMINAL or 'cycle_driver_missing' in events or a.one_shot:
            state.update(status='delivered_terminal_event' if remote['status'] in TERMINAL or 'cycle_driver_missing' in events else 'delivered_one_shot_event',finished=now())
            write(a.output_dir/'watcher_state.json',state);return
      write(a.output_dir/'watcher_state.json',state)
    except RpcError as error:
      state.update(status='native_delivery_failed',last_error=str(error),finished=now())
      write(a.output_dir/'watcher_state.json',state)
      raise
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as error:
      state['connection_errors']+=1
      state.update(last_error=str(error),last_error_time=now())
      write(a.output_dir/'watcher_state.json',state)
      print(f'{now()} monitor error (not a training restart): {error}',flush=True)
    time.sleep(a.poll_seconds)


if __name__=='__main__':main()
