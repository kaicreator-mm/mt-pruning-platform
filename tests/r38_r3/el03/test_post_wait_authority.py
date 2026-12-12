import json,unittest,tempfile,time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import admission_wait as w
import live_entry as l
import source_local_agent as a
from test_recovery_policy import snap,Clock
FAKE_L=SimpleNamespace(LEASE='/fixture/lease',legacy_lease_json=json.loads)
def noop(event):pass
class Settle(unittest.TestCase):
    def test_reoccupied_after_refresh_rewaits_within_original_deadline(self):
        # Ready wait, authority refreshed, then re-occupied: the SAME original
        # deadline governs the bounded rewait, and the binding reauth runs again
        # before the final quick probe admits.
        c=Clock();wait_events=[];gate_deadlines=[];probes=iter([snap(gpu_compute_apps=1),snap(),snap()]);deadline=900
        def gate():
            gate_deadlines.append(deadline)
            return w.wait_gate(FAKE_L,deadline,wait_events.append,clock=c.now,sleep=c.sleep,probe=lambda:next(probes))
        quicks=iter([['gpu_used_mib'],[]]);refreshes=[]
        def reauth():
            refreshes.append(len(refreshes)+1)
            return 'fresh%d'%len(refreshes)
        fresh,s=w.settle(900,noop,gate=gate,quick=lambda:next(quicks),reauth=reauth,clock=c.now)
        self.assertEqual(fresh,'fresh2')
        self.assertEqual([e['event'] for e in wait_events],['RESOURCE_SNAPSHOT','RESOURCE_SNAPSHOT','RESOURCE_SNAPSHOT'])
        self.assertEqual(gate_deadlines,[900,900])
        self.assertLessEqual(c.t,900)
        self.assertEqual(s['gpu_used_mib'],0)
    def test_reoccupied_event_keeps_blockers_and_reason(self):
        events=[];gate_calls=[]
        def gate():
            gate_calls.append(1)
            if len(gate_calls)>1:raise TimeoutError('resource wait deadline')
            return {'gpu_used_mib':0}
        with self.assertRaises(TimeoutError):
            w.settle(900,events.append,gate=gate,quick=lambda:['locks_all_free'],reauth=lambda:True,clock=lambda:0)
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['event'],'ADMISSION_REOCCUPIED')
        self.assertEqual(events[0]['blockers'],['locks_all_free'])
        self.assertIn('bounded rewait',events[0]['reason'])
    def test_exhausted_deadline_forbids_admission(self):
        # Deadline already consumed: settle must not even probe or reauth.
        gate_called=[]
        with self.assertRaises(TimeoutError):
            w.settle(900,noop,gate=lambda:gate_called.append(1),quick=lambda:[],reauth=lambda:True,clock=lambda:901)
        self.assertEqual(gate_called,[])
    def test_rewait_exhausting_deadline_fails_closed(self):
        # Re-occupied after refresh and never free again: the bounded gate
        # times out at the ORIGINAL deadline; no admission, no second chance.
        c=Clock();wait_events=[];refreshes=[]
        def gate():return w.wait_gate(FAKE_L,25,wait_events.append,clock=c.now,sleep=c.sleep,probe=lambda:snap(gpu_used_mib=329,gpu_compute_apps=1))
        with self.assertRaises(TimeoutError):
            w.settle(25,noop,gate=gate,quick=lambda:[],reauth=lambda:refreshes.append(1),clock=c.now)
        self.assertEqual(refreshes,[])
        self.assertEqual(wait_events[-1]['event'],'DEFERRED_RESOURCE')
        self.assertEqual(c.t,25)
    def test_quick_probe_is_deadline_checked_single_read(self):
        def explode():raise AssertionError('probe must not run past deadline')
        with self.assertRaises(TimeoutError):w.quick_blockers(FAKE_L,10,noop,clock=lambda:11,probe=explode)
        events=[];s=w.quick_blockers(FAKE_L,10,events.append,clock=lambda:9,probe=lambda:snap(gpu_compute_apps=2))
        self.assertEqual(s,['gpu_compute_apps'])
        self.assertEqual(events[0]['blockers'],['gpu_compute_apps'])
        self.assertEqual(events[0]['snapshot']['gpu_compute_apps'],2)
class Agent(unittest.TestCase):
    def setUp(self):
        self.old=Path('v2-authoritative.json').read_bytes()
        self.raw=Path('v7-proposal.json').read_bytes()
        self.head='a'*40;self.tree='b'*40
    def fixture(self,st,*,root):
        journal=root/'journal';ticket=root/'ticket';out=root/'out'
        for name,value in [('JOURNAL',journal),('TICKET',ticket),('OUTPUT',out)]:
            st.enter_context(patch.object(a,name,value))
        st.enter_context(patch.object(l,'__file__',str(l.SUCCESSOR_STAGE/'live_entry.py')))
        st.enter_context(patch.object(l,'check_interpreter'))
        st.enter_context(patch.object(a,'DRAFT_ONLY',False))
        st.enter_context(patch.object(a.Path,'read_text',return_value='/user.slice/'+a.AGENT_UNIT+'.service'))
        st.enter_context(patch.object(a,'raw_git',side_effect=lambda path,head:self.old if head==a.V2_HEAD else self.raw))
        st.enter_context(patch.object(l,'verify_stage',return_value=True))
        return journal,ticket,out
    def test_drift_during_wait_blocks_request_and_claim(self):
        # Authority valid at entry, revoked during the reserved-phase wait:
        # the post-wait refresh must stop the dispatch before any POST.
        with tempfile.TemporaryDirectory() as d,ExitStack() as st:
            journal,ticket,out=self.fixture(st,root=Path(d))
            st.enter_context(patch.object(a,'exact_authority',side_effect=[{'body':'r1'},{'body':'r2'},{'body':'r3'},ValueError('authority revoked during wait')]))
            st.enter_context(patch.object(a,'unique_source'))
            st.enter_context(patch.object(a,'check_resources',return_value={'gpu_used_mib':0}))
            st.enter_context(patch.object(a,'check_resources_once',return_value=[]))
            post=st.enter_context(patch.object(a,'post_event'))
            controller=st.enter_context(patch.object(l,'controller'))
            with self.assertRaisesRegex(ValueError,'authority revoked during wait'):a.run(self.head,self.tree,123)
            post.assert_not_called();controller.assert_not_called();self.assertFalse(ticket.exists())
            terminal=json.loads((journal/'terminal.json').read_bytes())
            self.assertEqual((terminal['status'],terminal['phase']),('HOLD_NO_REPLAY','pre-request'))
    def test_completed_during_wait_blocks_request(self):
        # The task completed elsewhere while waiting: the post-wait ledger and
        # uniqueness refresh must refuse a replay instead of re-executing.
        with tempfile.TemporaryDirectory() as d,ExitStack() as st:
            journal,ticket,out=self.fixture(st,root=Path(d))
            st.enter_context(patch.object(a,'exact_authority',return_value={'body':'r'}))
            st.enter_context(patch.object(a,'unique_source',side_effect=[None,None,None,ValueError('output or ticket exists')]))
            st.enter_context(patch.object(a,'check_resources',return_value={'gpu_used_mib':0}))
            st.enter_context(patch.object(a,'check_resources_once',return_value=[]))
            post=st.enter_context(patch.object(a,'post_event'))
            controller=st.enter_context(patch.object(l,'controller'))
            with self.assertRaisesRegex(ValueError,'output or ticket exists'):a.run(self.head,self.tree,123)
            post.assert_not_called();controller.assert_not_called()
    def test_completed_task_is_never_reexecuted(self):
        # Existing output from a finished run is refused before reservation.
        with tempfile.TemporaryDirectory() as d,ExitStack() as st:
            journal,ticket,out=self.fixture(st,root=Path(d))
            st.enter_context(patch.object(a,'exact_authority',return_value={'body':'r'}))
            st.enter_context(patch.object(a,'check_resources',return_value={'gpu_used_mib':0}))
            out.mkdir()
            post=st.enter_context(patch.object(a,'post_event'))
            with self.assertRaisesRegex(ValueError,'output or ticket exists'):a.run(self.head,self.tree,123)
            post.assert_not_called();self.assertFalse(journal.exists())
    def test_recovered_wait_executes_exactly_once_with_fresh_authority(self):
        # Wait, re-occupied once, recover with valid authority: exactly one
        # Request, one Claim, one controller invocation; each wait return is
        # followed by a fresh authority read before the next admission step.
        with tempfile.TemporaryDirectory() as d,ExitStack() as st:
            journal,ticket,out=self.fixture(st,root=Path(d))
            st.enter_context(patch.object(a,'exact_authority',side_effect=[{'body':'pre-wait'},{'body':'after-wait-1'},{'body':'after-rewait'},{'body':'pre-request-gate'},{'body':'after-wait-2'}]))
            st.enter_context(patch.object(a,'unique_source'))
            st.enter_context(patch.object(a,'check_resources',return_value={'gpu_used_mib':0}))
            st.enter_context(patch.object(a,'check_resources_once',side_effect=[['gpu_used_mib'],[],[]]))
            event=st.enter_context(patch.object(a,'post_event',side_effect=[{'id':101,'body':'request'},{'id':102,'body':'claim'}]))
            def execute(t,p,h,o,*,resource_check,quick_check,deadline,record):
                o.mkdir();(o/'controller-terminal.json').write_bytes(b'{}')
                return 0
            st.enter_context(patch.object(l,'controller',side_effect=execute))
            self.assertEqual(a.run(self.head,self.tree,123),0)
            self.assertEqual(event.call_count,2)
            self.assertEqual(json.loads((journal/'reservation.json').read_bytes())['status'],'RESERVED_NO_REPLAY')
            self.assertEqual(json.loads((journal/'terminal.json').read_bytes())['status'],'CONTROLLER_RETURNED_NO_REPLAY')
    def test_deadline_exhausted_before_dispatch_forbids_start(self):
        # Reservation exists but the total budget expired before dispatch:
        # no Request, no Claim, HOLD.
        with tempfile.TemporaryDirectory() as d,ExitStack() as st:
            journal,ticket,out=self.fixture(st,root=Path(d))
            st.enter_context(patch.object(a,'exact_authority',return_value={'body':'r'}))
            st.enter_context(patch.object(a,'unique_source'))
            st.enter_context(patch.object(a,'check_resources',return_value={'gpu_used_mib':0}))
            st.enter_context(patch.object(a,'check_resources_once',return_value=[]))
            clock=[0];calls=[0];original=a.settle
            def settle_then_expire(*args,**kw):
                result=original(*args,**kw)
                calls[0]+=1
                if calls[0]==2:clock[0]=901
                return result
            st.enter_context(patch.object(a,'time',SimpleNamespace(monotonic=lambda:clock[0])))
            st.enter_context(patch.object(a,'settle',side_effect=settle_then_expire))
            post=st.enter_context(patch.object(a,'post_event'))
            controller=st.enter_context(patch.object(l,'controller'))
            with self.assertRaisesRegex(ValueError,'admission deadline before dispatch'):a.run(self.head,self.tree,123)
            post.assert_not_called();controller.assert_not_called();self.assertFalse(ticket.exists())
            terminal=json.loads((journal/'terminal.json').read_bytes())
            self.assertEqual((terminal['status'],terminal['phase']),('HOLD_NO_REPLAY','request'))
class Controller(unittest.TestCase):
    def test_drift_during_prewrapper_wait_blocks_wrapper(self):
        # Authority valid before the controller wait, revoked after it: the
        # post-wait refresh must stop before output creation or wrapper launch.
        with tempfile.TemporaryDirectory() as d,ExitStack() as st:
            out=Path(d)/'out'
            st.enter_context(patch.object(l,'check_interpreter'))
            st.enter_context(patch.object(l,'authenticate',side_effect=[True,ValueError('authority revoked before wrapper')]))
            st.enter_context(patch.object(l,'verify_stage',return_value=True))
            runmock=st.enter_context(patch.object(l.subprocess,'run'))
            t=dict(batch=l.SUCCESSOR_BATCH,unit=l.SUCCESSOR_BATCH,holder='r38-r3-el03-controller')
            with self.assertRaisesRegex(ValueError,'authority revoked before wrapper'):
                l.controller(t,None,None,out,resource_check=lambda:{'gpu_used_mib':0},quick_check=lambda:[],deadline=time.monotonic()+900,record=noop)
            runmock.assert_not_called();self.assertFalse(out.exists())
    def test_exhausted_deadline_forbids_wrapper(self):
        with tempfile.TemporaryDirectory() as d,ExitStack() as st:
            out=Path(d)/'out'
            st.enter_context(patch.object(l,'check_interpreter'))
            st.enter_context(patch.object(l,'authenticate',return_value=True))
            st.enter_context(patch.object(l,'verify_stage',return_value=True))
            runmock=st.enter_context(patch.object(l.subprocess,'run'))
            t=dict(batch=l.SUCCESSOR_BATCH,unit=l.SUCCESSOR_BATCH,holder='r38-r3-el03-controller')
            with self.assertRaises(TimeoutError):
                l.controller(t,None,None,out,resource_check=lambda:{'gpu_used_mib':0},quick_check=lambda:[],deadline=0,record=noop)
            runmock.assert_not_called();self.assertFalse(out.exists())
    def test_reoccupied_after_refresh_rewaits_before_wrapper(self):
        # Resources re-occupied during the post-wait authority reads: bounded
        # rewait within the same deadline, then the wrapper attempt starts.
        with tempfile.TemporaryDirectory() as d,ExitStack() as st:
            out=Path(d)/'out'
            st.enter_context(patch.object(l,'check_interpreter'))
            st.enter_context(patch.object(l,'authenticate',return_value=True))
            st.enter_context(patch.object(l,'verify_stage',return_value=True))
            events=[]
            st.enter_context(patch.object(l,'history_snapshot',return_value=(b'',b'')))
            st.enter_context(patch.object(l,'no_unit_or_worker',return_value={}))
            st.enter_context(patch.object(l.subprocess,'run',side_effect=RuntimeError('fixture wrapper stop')))
            t=dict(batch=l.SUCCESSOR_BATCH,unit=l.SUCCESSOR_BATCH,holder='r38-r3-el03-controller')
            quicks=iter([['gpu_used_mib'],[]])
            with self.assertRaisesRegex(RuntimeError,'fixture wrapper stop'):
                l.controller(t,None,None,out,resource_check=lambda:{'gpu_used_mib':0},quick_check=lambda:next(quicks),deadline=time.monotonic()+900,record=events.append)
            self.assertEqual([e['event'] for e in events if e['event']=='ADMISSION_REOCCUPIED'],['ADMISSION_REOCCUPIED'])
            self.assertTrue((out/'controller-attempt.json').exists())
if __name__=='__main__':unittest.main()
