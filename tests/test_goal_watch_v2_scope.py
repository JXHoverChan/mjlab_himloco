"""Explicitly authorize the new user-approved experiment root, not arbitrary paths."""
import unittest
from scripts.watch_lp_acrl_goal import REMOTE_ROOT
import scripts.watch_lp_acrl_goal as watcher


class GoalWatchV2ScopeTests(unittest.TestCase):
    def test_existing_and_new_campaign_roots(self):
        for part in ('lp_acrl_target10001/2026-11-10/campaign/state.json',
                     'blind_locomotion_v2/2026-11-10/baseline_audit_HIM31/state.json'):
            path=REMOTE_ROOT+'/artifacts/experiment/'+part
            self.assertEqual(watcher.validate_remote_state_path(path),path)

    def test_unknown_experiment_and_traversal_are_not_authorized(self):
        for path in [REMOTE_ROOT+'/artifacts/experiment/other/state.json',
                     REMOTE_ROOT+'/artifacts/experiment/blind_locomotion_v2/../../other/state.json',
                     '/tmp/state.json',REMOTE_ROOT+'/artifacts/experiment/blind_locomotion_v2_fake/state.json']:
            with self.subTest(path=path),self.assertRaises(ValueError):
                watcher.validate_remote_state_path(path)


class ActiveNotificationRecoveryTests(unittest.TestCase):
    def test_preserves_current_run_seen_and_deadline_with_no_goal_write(self):
        from hashlib import sha256
        from unittest.mock import patch
        cfg={'thread_id':watcher.THREAD,'objective_sha256':sha256(b'fixed').hexdigest(),
             'goal_created_at':42,'run_started':'fixed-server-run',
             'current_campaign_pointer':None,'active_goal_events':True,'remote_state':'original',
             'max_watch_hours':5.,'armed_at':'2026-11-15T10:00:00-05:00'}
        state={'status':'armed','seen':['evaluation_complete:501'],'started':cfg['armed_at']}
        goal={'status':'active','objective':'fixed','createdAt':42}
        remote={'started':'fixed-server-run','status':'needs_diagnosis'}
        with patch.object(watcher.time,'time',return_value=1794756000.):
            restored,next_state=watcher.recover_active_event_watch({**cfg,'armed_at':'later'},cfg,state,goal,remote)
            self.assertEqual(restored['armed_at'],cfg['armed_at'])
            self.assertEqual(next_state['seen'],state['seen'])
            for changed in ({**cfg,'run_started':'different'},{**cfg,'goal_created_at':43}):
                with self.assertRaisesRegex(RuntimeError,'exact previous'):
                    watcher.recover_active_event_watch(changed,cfg,state,goal,remote)
            with self.assertRaisesRegex(RuntimeError,'not actively accepting'):
                watcher.recover_active_event_watch(cfg,cfg,state,{**goal,'status':'paused'},remote)


if __name__=='__main__':unittest.main()
